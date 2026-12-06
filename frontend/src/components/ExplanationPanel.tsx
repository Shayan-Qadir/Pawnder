import React from 'react';
import { Scenario } from '../services/api';
import { Brain, Flame, AlertTriangle } from 'lucide-react';

interface Props {
  scenario: Scenario;
  showHeatmap: boolean;
  onToggleHeatmap: () => void;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function Bar({ value, max = 1, color = '#81b64c' }: { value: number; max?: number; color?: string }) {
  const w = Math.max(2, Math.min(100, (Math.abs(value) / (max || 1)) * 100));
  return (
    <div className="h-1.5 w-full bg-[#1e1c19] rounded">
      <div className="h-1.5 rounded" style={{ width: `${w}%`, backgroundColor: color }} />
    </div>
  );
}

export const ExplanationPanel: React.FC<Props> = ({ scenario, showHeatmap, onToggleHeatmap }) => {
  const exp = scenario.explanation;
  const kindLabel: Record<string, string> = {
    private: 'Private fine-tuned model',
    global: 'Global champion model',
    baseline: 'kNN baseline',
    fallback: 'Fallback (no model)',
  };

  return (
    <div className="w-full bg-[#262421] border border-[#363431] rounded-xl p-4 space-y-4 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-bold text-white flex items-center gap-2">
          <Brain className="w-4 h-4 text-[#81b64c]" /> Why this drill?
        </h3>
        <div className="flex items-center gap-2">
          <span className="px-2 py-0.5 rounded-full bg-[#1e1c19] border border-[#363431] text-stone-300">
            {kindLabel[scenario.model_kind ?? 'global']}
            {scenario.model_version ? ` · registry v${scenario.model_version}` : ''}
          </span>
          {scenario.inference_ms != null && (
            <span className="text-stone-500 font-mono">{scenario.inference_ms} ms</span>
          )}
        </div>
      </div>

      {scenario.private_model_stale && (
        <p className="flex items-start gap-1.5 text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg p-2">
          <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
          A newer champion model was promoted after your private model was trained, so the champion
          is serving you. Re-import to re-personalize from it.
        </p>
      )}

      {!exp ? (
        <p className="text-stone-400">This scenario was chosen without the neural model, so there is no explanation.</p>
      ) : (
        <>
          {/* Confidence */}
          <div className="space-y-1">
            <div className="flex justify-between text-stone-300">
              <span>Model confidence in this drill</span>
              <strong className="text-white">{pct(exp.confidence)}</strong>
            </div>
            <Bar value={exp.confidence} max={Math.max(exp.confidence, exp.top_alternatives[0]?.probability ?? 1)} />
            <p className="text-stone-500">
              Out of {exp.bank_size} positions from your own games · uniform chance would be{' '}
              {pct(1 / Math.max(1, exp.bank_size))} · uncertainty {pct(exp.uncertainty)}
            </p>
          </div>

          {/* Score decomposition */}
          <div className="grid grid-cols-2 gap-2">
            <div className="bg-[#1e1c19] rounded-lg p-2">
              <p className="text-stone-500">Similarity to your last blunder</p>
              <p className="text-white font-mono text-sm">{exp.score_components.similarity_to_last_blunder.toFixed(3)}</p>
            </div>
            <div className="bg-[#1e1c19] rounded-lg p-2">
              <p className="text-stone-500">Learned history pattern (GRU)</p>
              <p className="text-white font-mono text-sm">{exp.score_components.learned_history_pattern.toFixed(3)}</p>
            </div>
          </div>

          {/* History influence */}
          {exp.history_influence.length > 0 && (
            <div className="space-y-1.5">
              <p className="text-stone-300 font-semibold">Which past blunders drove the pick (occlusion)</p>
              {exp.history_influence.map((h) => (
                <div key={h.step} className="grid grid-cols-12 items-center gap-2">
                  <span className="col-span-5 text-stone-400 truncate" title={h.reason}>
                    #{h.step} {h.reason} {h.clock_remaining != null ? `· ${Math.round(h.clock_remaining)}s` : ''}
                  </span>
                  <div className="col-span-5">
                    <Bar value={h.influence} color={h.influence >= 0 ? '#81b64c' : '#ef4444'} />
                  </div>
                  <span className="col-span-2 text-right font-mono text-stone-300">{pct(h.influence)}</span>
                </div>
              ))}
            </div>
          )}

          {/* Alternatives */}
          <div className="space-y-1">
            <p className="text-stone-300 font-semibold">Top-5 candidates the model considered</p>
            {exp.top_alternatives.map((a) => (
              <div
                key={a.rank}
                className={`flex items-center justify-between rounded px-2 py-1 ${
                  a.selected ? 'bg-[#81b64c]/15 border border-[#81b64c]/40' : 'bg-[#1e1c19]'
                }`}
              >
                <span className="text-stone-300 truncate">
                  {a.rank}. {a.reason} <span className="text-stone-500">· {a.clock_bucket} · {a.opponent_rating_band}</span>
                </span>
                <span className="font-mono text-white">{pct(a.probability)}</span>
              </div>
            ))}
          </div>

          {/* Aux heads */}
          <div className="space-y-1">
            <p className="text-stone-300 font-semibold">Predicted clock pressure for you</p>
            {Object.entries(exp.predicted_clock_bucket).map(([b, p]) => (
              <div key={b} className="grid grid-cols-12 items-center gap-2">
                <span className="col-span-3 text-stone-400">{b}</span>
                <div className="col-span-7"><Bar value={p} color="#60a5fa" /></div>
                <span className="col-span-2 text-right font-mono text-stone-300">{pct(p)}</span>
              </div>
            ))}
          </div>

          <button
            onClick={onToggleHeatmap}
            className="w-full flex items-center justify-center gap-2 bg-[#363431] hover:bg-[#464441] text-white py-1.5 rounded-lg transition"
          >
            <Flame className="w-3.5 h-3.5 text-red-400" />
            {showHeatmap ? 'Hide board saliency map' : 'Show board saliency map (what the model looked at)'}
          </button>
          <p className="text-[10px] text-stone-500 leading-relaxed">
            Methods: {exp.methods.confidence}; {exp.methods.history_influence}; {exp.methods.saliency}.
          </p>
        </>
      )}
    </div>
  );
};
