export interface UserProfile {
  username: string;
  source: string;
  player_rating: number;
  total_games: number;
  losses_analyzed: number;
  blunders_extracted: number;
  games_analyzed: number;
  training_pairs: number;
  personalized_model: boolean;
  model_reused?: boolean;
  weaknesses: string[];
  sample_blunders: any[];
}

export interface Scenario {
  scenario_id: string;
  fen: string;
  player_color: 'white' | 'black';
  clock_remaining: number;
  clock_bucket: string;
  opponent_rating_band: string;
  target_elo: number;
  reason: string;
  model_kind?: 'private' | 'global' | 'baseline' | 'fallback';
  model_version?: number | null;
  private_model_stale?: boolean;
  confidence?: number | null;
  inference_ms?: number | null;
  explanation?: Explanation | null;
}

export interface Explanation {
  confidence: number;
  uncertainty: number;
  bank_size: number;
  top_alternatives: {
    rank: number;
    probability: number;
    reason: string;
    clock_bucket: string;
    opponent_rating_band: string;
    fen: string;
    selected: boolean;
  }[];
  score_components: {
    learned_history_pattern: number;
    similarity_to_last_blunder: number;
    total: number;
  };
  history_influence: {
    step: number;
    reason: string;
    clock_remaining?: number;
    ply?: number;
    influence: number;
    raw_score_drop: number;
  }[];
  saliency: Record<string, number>;
  predicted_clock_bucket: Record<string, number>;
  predicted_rating_band: Record<string, number>;
  methods: Record<string, string>;
}

export interface PracticeMoveResult {
  is_legal: boolean;
  engine_move_uci?: string;
  engine_move_san?: string;
  fen_after_player?: string;
  fen_after: string;
  evaluation_cp: number;
  game_over: boolean;
  status: string;
  result?: string | null;
}

const API_BASE = '/api';

export async function importUser(username: string): Promise<UserProfile> {
  const res = await fetch(`${API_BASE}/user/import`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    // Chess.com is the only player-facing platform.
    body: JSON.stringify({ username, max_months: 2 }),
  });
  if (!res.ok) throw new Error('Failed to import user');
  return res.json();
}

export async function predictScenario(
  username?: string,
  playerRating = 1300,
  useBaseline = false,
  targetElo?: number
): Promise<Scenario> {
  const res = await fetch(`${API_BASE}/scenario/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      username,
      player_rating: playerRating,
      use_baseline: useBaseline,
      // Omit target_elo so the server derives Stockfish strength from the
      // scenario itself (opponent band + clock pressure).
      ...(targetElo !== undefined ? { target_elo: targetElo } : {}),
    }),
  });
  if (!res.ok) throw new Error('Failed to predict scenario');
  return res.json();
}

export async function submitMove(
  fen: string,
  moveUci: string,
  targetElo: number
): Promise<PracticeMoveResult> {
  const res = await fetch(`${API_BASE}/practice/move`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ fen, move_uci: moveUci, target_elo: targetElo }),
  });
  if (!res.ok) throw new Error('Failed to submit move');
  return res.json();
}

export async function sendFeedback(
  scenarioId: string,
  username: string,
  result: 'win' | 'loss' | 'draw',
  score = 5
) {
  return fetch(`${API_BASE}/practice/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      scenario_id: scenarioId,
      username,
      result,
      user_feedback_score: score,
    }),
  });
}

// ---- Ops (monitoring, retraining, registry) ------------------------------

function opsHeaders(token?: string): HeadersInit {
  const h: Record<string, string> = { 'Content-Type': 'application/json' };
  if (token) h['X-Ops-Token'] = token;
  return h;
}

async function opsPost(path: string, body: unknown, token?: string) {
  const res = await fetch(path, {
    method: 'POST',
    headers: opsHeaders(token),
    body: JSON.stringify(body ?? {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

export const getOpsStatus = async () => (await fetch(`${API_BASE}/ops/status`)).json();
export const getDrift = async () => (await fetch(`${API_BASE}/monitoring/drift`)).json();
export const simulateDrift = (token?: string, n = 100) =>
  opsPost(`${API_BASE}/ops/simulate-drift`, { n, as_user: 'drift_demo' }, token);
export const triggerRetrain = (token?: string, sabotage = false) =>
  opsPost(`${API_BASE}/ops/retrain`, { sabotage, reason: sabotage ? 'Ops panel: sabotaged challenger demo' : 'Ops panel: manual retrain' }, token);
export const rollbackModel = (token?: string, toVersion?: number) =>
  opsPost(`${API_BASE}/ops/rollback`, { to_version: toVersion ?? null }, token);
export const resetDriftWindow = (token?: string) => opsPost(`${API_BASE}/monitoring/reset`, {}, token);
