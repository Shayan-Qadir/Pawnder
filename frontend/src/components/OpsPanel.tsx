import React, { useCallback, useEffect, useState } from 'react';
import {
  getDrift,
  getOpsStatus,
  resetDriftWindow,
  rollbackModel,
  simulateDrift,
  triggerRetrain,
} from '../services/api';
import { Activity, GitBranch, Loader2, RefreshCw, RotateCcw, ShieldAlert, Waves, ExternalLink } from 'lucide-react';

const env = ((import.meta as any).env ?? {}) as Record<string, string | undefined>;
const host = typeof window !== 'undefined' ? `${window.location.protocol}//${window.location.hostname}` : '';
const LINKS = [
  { label: 'Grafana', url: env.VITE_GRAFANA_URL || `${host}:3001` },
  { label: 'Prometheus', url: env.VITE_PROMETHEUS_URL || `${host}:9090` },
  { label: 'MLflow registry', url: env.VITE_MLFLOW_URL || `${host}:5000` },
];

const statusColor: Record<string, string> = {
  champion: 'text-[#81b64c] border-[#81b64c]/50 bg-[#81b64c]/10',
  challenger: 'text-sky-300 border-sky-400/40 bg-sky-400/10',
  rejected: 'text-red-300 border-red-400/40 bg-red-400/10',
  rolled_back: 'text-amber-300 border-amber-400/40 bg-amber-400/10',
  archived: 'text-stone-400 border-stone-500/40 bg-stone-500/10',
};

function loadToken(): string {
  try {
    return window.sessionStorage.getItem('pawnder-ops-token') ?? '';
  } catch {
    return '';
  }
}

export const OpsPanel: React.FC = () => {
  const [status, setStatus] = useState<any>(null);
  const [drift, setDrift] = useState<any>(null);
  const [token, setToken] = useState<string>(loadToken());
  const [busy, setBusy] = useState<string | null>(null);
  const [message, setMessage] = useState<string>('');

  const refresh = useCallback(async () => {
    try {
      const [s, d] = await Promise.all([getOpsStatus(), getDrift()]);
      setStatus(s);
      setDrift(d);
    } catch (e) {
      setMessage('Could not reach the API.');
    }
  }, []);

  useEffect(() => {
    refresh();
    const id = window.setInterval(refresh, 3000);
    return () => window.clearInterval(id);
  }, [refresh]);

  const run = async (label: string, fn: () => Promise<any>) => {
    setBusy(label);
    setMessage('');
    try {
      const res = await fn();
      setMessage(`${label}: ${JSON.stringify(res).slice(0, 220)}`);
    } catch (e: any) {
      setMessage(`${label} failed: ${e.message}`);
    } finally {
      setBusy(null);
      refresh();
    }
  };

  const saveToken = (t: string) => {
    setToken(t);
    try {
      window.sessionStorage.setItem('pawnder-ops-token', t);
    } catch {
      /* storage unavailable: keep in memory */
    }
  };

  const retrain = status?.retrain ?? {};
  const latest = status?.latest_retrain;
  const features = drift?.features ?? {};

  return (
    <div className="max-w-7xl w-full mx-auto p-4 md:p-6 space-y-5 text-sm">
      {/* Controls */}
      <div className="bg-[#262421] border border-[#363431] rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#81b64c]" /> MLOps control room
          </h2>
          <div className="flex flex-wrap gap-2">
            {LINKS.map((l) => (
              <a key={l.label} href={l.url} target="_blank" rel="noreferrer"
                 className="text-xs flex items-center gap-1 text-stone-300 hover:text-white bg-[#1e1c19] border border-[#363431] px-2 py-1 rounded-lg">
                {l.label} <ExternalLink className="w-3 h-3" />
              </a>
            ))}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button disabled={!!busy} onClick={() => run('Simulate drift', () => simulateDrift(token))}
                  className="bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-black font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5">
            <Waves className="w-4 h-4" /> 1. Feed drifted batch
          </button>
          <button disabled={!!busy || retrain.running} onClick={() => run('Retrain', () => triggerRetrain(token))}
                  className="bg-[#81b64c] hover:bg-[#a3d160] disabled:opacity-50 text-black font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5">
            <RefreshCw className="w-4 h-4" /> Retrain now
          </button>
          <button disabled={!!busy || retrain.running} onClick={() => run('Sabotaged retrain', () => triggerRetrain(token, true))}
                  className="bg-[#363431] hover:bg-[#464441] disabled:opacity-50 text-red-300 px-3 py-1.5 rounded-lg flex items-center gap-1.5">
            <ShieldAlert className="w-4 h-4" /> Retrain with a bad challenger
          </button>
          <button disabled={!!busy || retrain.running} onClick={() => run('Rollback', () => rollbackModel(token))}
                  className="bg-[#363431] hover:bg-[#464441] disabled:opacity-50 text-amber-300 px-3 py-1.5 rounded-lg flex items-center gap-1.5">
            <RotateCcw className="w-4 h-4" /> Roll back champion
          </button>
          <button disabled={!!busy} onClick={() => run('Reset window', () => resetDriftWindow(token))}
                  className="bg-[#1e1c19] hover:bg-[#363431] border border-[#363431] text-stone-300 px-3 py-1.5 rounded-lg">
            Reset drift window
          </button>
          {status?.ops_token_required && (
            <input type="password" value={token} onChange={(e) => saveToken(e.target.value)} placeholder="Ops token"
                   className="ml-auto bg-[#1e1c19] border border-[#363431] text-white px-2 py-1.5 rounded-lg text-xs outline-none" />
          )}
        </div>
        {busy && <p className="text-xs text-[#81b64c] flex items-center gap-1.5"><Loader2 className="w-3 h-3 animate-spin" /> {busy}...</p>}
        {message && <p className="text-xs text-stone-400 font-mono break-all">{message}</p>}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Drift */}
        <div className="bg-[#262421] border border-[#363431] rounded-xl p-4 space-y-3 lg:col-span-2">
          <div className="flex items-center justify-between">
            <h3 className="font-bold text-white">Input drift vs. training reference</h3>
            <span className={`text-xs font-bold px-2 py-0.5 rounded-full border ${
              drift?.drift_detected ? 'text-red-300 border-red-400/50 bg-red-500/10 animate-pulse'
                : 'text-[#81b64c] border-[#81b64c]/50 bg-[#81b64c]/10'}`}>
              {drift?.drift_detected ? 'DRIFT DETECTED' : drift?.status === 'insufficient_data' ? 'COLLECTING' : 'NO DRIFT'}
            </span>
          </div>
          <p className="text-xs text-stone-400">
            Window: {drift?.n_inputs ?? 0} inputs / {drift?.n_predictions ?? 0} predictions (min {drift?.min_samples}) ·
            drifted share {((drift?.drift_share ?? 0) * 100).toFixed(0)}% (alert at {((drift?.thresholds?.drift_share ?? 0.5) * 100).toFixed(0)}%) ·
            reference n={drift?.reference_n} (model v{drift?.reference_version ?? '?'})
          </p>
          <table className="w-full text-xs">
            <thead className="text-stone-500 text-left">
              <tr><th className="py-1">Feature</th><th>PSI</th><th>KS p-value</th><th>Reference</th><th>Live</th><th></th></tr>
            </thead>
            <tbody>
              {Object.entries(features).map(([name, f]: [string, any]) => (
                <tr key={name} className="border-t border-[#363431]">
                  <td className="py-1 text-stone-300">{name}</td>
                  <td className="font-mono">{f.psi}</td>
                  <td className="font-mono">{f.ks_pvalue ?? '—'}</td>
                  <td className="font-mono text-stone-400">{f.type === 'numeric' ? f.ref_mean : Object.keys(f.ref_dist ?? {}).slice(0, 3).join(', ')}</td>
                  <td className="font-mono text-stone-400">{f.type === 'numeric' ? f.live_mean : Object.keys(f.live_dist ?? {}).slice(0, 3).join(', ')}</td>
                  <td>{f.drifted ? <span className="text-red-400 font-bold">drift</span> : <span className="text-stone-500">ok</span>}</td>
                </tr>
              ))}
              {Object.keys(features).length === 0 && (
                <tr><td colSpan={6} className="py-2 text-stone-500">Not enough live inputs yet. Generate scenarios or feed a batch.</td></tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Retraining */}
        <div className="bg-[#262421] border border-[#363431] rounded-xl p-4 space-y-2">
          <h3 className="font-bold text-white flex items-center gap-2"><RefreshCw className={`w-4 h-4 ${retrain.running ? 'animate-spin text-[#81b64c]' : 'text-stone-400'}`} /> Retraining</h3>
          <p className="text-xs text-stone-400">State: <strong className="text-white">{retrain.state ?? 'idle'}</strong>{retrain.trigger ? ` · trigger: ${retrain.trigger}` : ''}</p>
          {retrain.step && <p className="text-xs text-stone-400">Step: {retrain.step}</p>}
          <p className="text-xs text-stone-400">Auto-retrain on drift: {retrain.auto ? 'on' : 'off'} · cooldown {retrain.cooldown_remaining_s ?? 0}s · pending batches {retrain.pending_batches ?? 0}</p>
          {retrain.outcome && (
            <p className={`text-xs font-semibold ${retrain.outcome === 'promoted' ? 'text-[#81b64c]' : 'text-amber-300'}`}>
              Last outcome: {retrain.outcome.toUpperCase()} — {retrain.why}
            </p>
          )}
          {retrain.error && <p className="text-xs text-red-400">Error: {retrain.error}</p>}
          {latest?.fixed && (
            <table className="w-full text-xs mt-2">
              <thead className="text-stone-500 text-left"><tr><th>Metric</th><th>Champion</th><th>Challenger</th></tr></thead>
              <tbody>
                {['top5', 'category', 'clock_bucket_acc', 'rating_band_acc'].map((m) => (
                  <tr key={m} className="border-t border-[#363431]">
                    <td className="py-0.5 text-stone-400">{m} <span className="text-stone-600">(frozen)</span></td>
                    <td className="font-mono">{latest.fixed.champion?.[m]}</td>
                    <td className="font-mono">{latest.fixed.challenger?.[m]}</td>
                  </tr>
                ))}
                {latest.new?.champion && ['clock_bucket_acc', 'rating_band_acc', 'top5'].map((m) => (
                  <tr key={`new-${m}`} className="border-t border-[#363431]">
                    <td className="py-0.5 text-stone-400">{m} <span className="text-amber-500/80">(new data)</span></td>
                    <td className="font-mono">{latest.new.champion?.[m]}</td>
                    <td className="font-mono">{latest.new.challenger?.[m]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Registry */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-[#262421] border border-[#363431] rounded-xl p-4 space-y-2">
          <h3 className="font-bold text-white flex items-center gap-2"><GitBranch className="w-4 h-4 text-[#81b64c]" /> Model registry (champion: v{status?.champion ?? '?'})</h3>
          <table className="w-full text-xs">
            <thead className="text-stone-500 text-left"><tr><th className="py-1">Version</th><th>Status</th><th>Source</th><th>MLflow</th><th>Created</th></tr></thead>
            <tbody>
              {(status?.versions ?? []).slice().reverse().map((v: any) => (
                <tr key={v.version} className="border-t border-[#363431]">
                  <td className="py-1 font-mono text-white">v{v.version}</td>
                  <td><span className={`px-1.5 py-0.5 rounded border ${statusColor[v.status] ?? ''}`}>{v.status}</span></td>
                  <td className="text-stone-400">{v.source}</td>
                  <td className="font-mono text-stone-400">{v.mlflow_version ?? '—'}</td>
                  <td className="text-stone-500">{v.created}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="bg-[#262421] border border-[#363431] rounded-xl p-4 space-y-1">
          <h3 className="font-bold text-white">Promotion / rollback history</h3>
          {(status?.events ?? []).slice().reverse().map((e: any, i: number) => (
            <p key={i} className="text-xs text-stone-400 font-mono">
              <span className="text-stone-500">{e.ts}</span>{' '}
              <span className={e.action === 'promote' ? 'text-[#81b64c]' : e.action === 'rollback' ? 'text-amber-300' : e.action === 'reject' ? 'text-red-300' : 'text-sky-300'}>
                {e.action}
              </span>{' '}
              {e.from != null ? `v${e.from} → ` : ''}{e.to != null ? `v${e.to}` : ''} — {e.reason}
            </p>
          ))}
        </div>
      </div>
    </div>
  );
};
