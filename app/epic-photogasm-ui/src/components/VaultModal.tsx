import { useState } from 'react';
import { X, Lock, ShieldCheck, KeyRound, Copy, Check, AlertTriangle, RefreshCw } from 'lucide-react';
import {
  VaultSyncState,
  getVaultPublicKey,
  getVaultSecretKey,
  importVaultSecretKey,
  generateVaultKeypair,
  registerPubkeyOnServer,
} from '../services/vault';
import { API_URL } from '../config';

interface VaultModalProps {
  isOpen: boolean;
  onClose: () => void;
  vaultState: VaultSyncState;
  onVaultUpdated: () => void;
}

export default function VaultModal({ isOpen, onClose, vaultState, onVaultUpdated }: VaultModalProps) {
  const [importInput, setImportInput] = useState('');
  const [copiedSk, setCopiedSk] = useState(false);
  const [showSk, setShowSk] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (!isOpen) return null;

  const localSk = getVaultSecretKey();
  const localPk = getVaultPublicKey();

  const handleCopySk = async () => {
    if (!localSk) return;
    try {
      await navigator.clipboard.writeText(localSk);
      setCopiedSk(true);
      setTimeout(() => setCopiedSk(false), 2000);
    } catch {
      setShowSk(true);
    }
  };

  const handleImport = async () => {
    setError(null);
    setSuccess(null);
    if (!importInput.trim()) return;
    setBusy(true);
    try {
      const serverPk =
        vaultState.status === 'unlocked'
          ? vaultState.pubkey
          : vaultState.status === 'needs_key' || vaultState.status === 'mismatch'
            ? vaultState.serverPubkey
            : null;

      const kp = importVaultSecretKey(importInput.trim());
      setImportInput('');

      if (!serverPk) {
        await registerPubkeyOnServer(API_URL, kp.publicKey, false).catch(() => {});
        setSuccess('Private key imported & synced with server.');
      } else if (kp.publicKey === serverPk) {
        setSuccess('Private key imported & vault unlocked!');
      } else {
        setSuccess(
          'Private key saved locally for decrypting matching images (server active key was not overwritten).'
        );
      }
      onVaultUpdated();
    } catch (err: any) {
      setError(err.message || 'Invalid private key');
    } finally {
      setBusy(false);
    }
  };

  const handleSyncLocalToServer = async () => {
    if (!localPk) return;
    setError(null);
    setSuccess(null);
    setBusy(true);
    try {
      await registerPubkeyOnServer(API_URL, localPk, true);
      setSuccess('Server updated to encrypt new images with this device key.');
      onVaultUpdated();
    } catch (err: any) {
      setError(err.message || 'Failed to update server public key');
    } finally {
      setBusy(false);
    }
  };

  const handleRotate = async () => {
    if (
      localSk &&
      !window.confirm(
        'Generate a new keypair for future images? Back up your current private key first so older encrypted images remain viewable.'
      )
    ) {
      return;
    }
    setError(null);
    setSuccess(null);
    setBusy(true);
    try {
      const kp = generateVaultKeypair();
      await registerPubkeyOnServer(API_URL, kp.publicKey, true);
      setSuccess('New keypair generated & registered on server.');
      onVaultUpdated();
    } catch (err: any) {
      setError(err.message || 'Failed to rotate keypair');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-md bg-zinc-900 border border-white/10 rounded-2xl p-5 text-zinc-100 shadow-2xl space-y-4 max-h-[90vh] overflow-y-auto">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Lock className="w-5 h-5 text-emerald-400" />
            <h2 className="text-lg font-semibold">Zero-Knowledge Vault</h2>
          </div>
          <button
            onClick={onClose}
            className="p-2 text-zinc-400 hover:text-zinc-100 rounded-full hover:bg-white/5"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Status Banner */}
        {vaultState.status === 'unlocked' && (
          <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 flex items-start gap-2.5 text-xs text-emerald-200">
            <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold text-emerald-300">Encryption Active</p>
              <p className="text-emerald-200/80 mt-0.5">
                Images and prompts are encrypted with X25519 + XSalsa20-Poly1305 before touching Vast.ai disk. Your private key never leaves this browser.
              </p>
            </div>
          </div>
        )}

        {(vaultState.status === 'needs_key' || vaultState.status === 'mismatch') && (
          <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 flex items-start gap-2.5 text-xs text-amber-200">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-2">
              <div>
                <p className="font-semibold text-amber-300">
                  {vaultState.status === 'needs_key' ? 'Private Key Required' : 'Key Mismatch'}
                </p>
                <p className="text-amber-200/80 mt-0.5">
                  The server is encrypting images with a public key that doesn&apos;t match this browser. Paste your backed-up Private Key below to decrypt them, or switch the server to use a different key for future images.
                </p>
              </div>
              {vaultState.status === 'mismatch' && localPk && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleSyncLocalToServer}
                  className="px-2.5 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/30 text-[11px] font-medium text-amber-200 transition-colors"
                >
                  Use This Browser&apos;s Key on Server
                </button>
              )}
            </div>
          </div>
        )}

        {/* Current Key Info */}
        {localPk && (
          <div className="space-y-2 bg-zinc-950/60 border border-white/5 rounded-xl p-3">
            <div className="flex items-center justify-between text-xs text-zinc-400">
              <span>Public Key (shared with server)</span>
            </div>
            <p className="font-mono text-[11px] text-zinc-300 break-all">{localPk}</p>

            {localSk && (
              <div className="pt-2 border-t border-white/5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs text-zinc-400">Private Key (device only)</span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setShowSk(!showSk)}
                      className="text-[11px] text-indigo-400 hover:text-indigo-300"
                    >
                      {showSk ? 'Hide' : 'Reveal'}
                    </button>
                    <button
                      type="button"
                      onClick={handleCopySk}
                      className="flex items-center gap-1 px-2 py-1 rounded-md bg-white/5 hover:bg-white/10 text-[11px] text-zinc-200"
                    >
                      {copiedSk ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                      {copiedSk ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                </div>
                {showSk && (
                  <p className="font-mono text-[11px] text-amber-300/90 break-all bg-black/40 p-2 rounded-lg">
                    {localSk}
                  </p>
                )}
              </div>
            )}
          </div>
        )}

        {/* Import Private Key */}
        <div className="space-y-2">
          <label className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
            <KeyRound className="w-3.5 h-3.5 text-indigo-400" />
            Import Private Key (from another device)
          </label>
          <div className="flex gap-2">
            <input
              type="password"
              value={importInput}
              onChange={(e) => setImportInput(e.target.value)}
              placeholder="Paste base64 private key..."
              className="flex-1 bg-zinc-950 border border-white/10 rounded-xl px-3 py-2 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500"
            />
            <button
              type="button"
              disabled={busy || !importInput.trim()}
              onClick={handleImport}
              className="px-3 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-medium text-white"
            >
              Import
            </button>
          </div>
        </div>

        {/* Rotate Keypair */}
        <div className="pt-2 border-t border-white/5 flex items-center justify-between gap-3">
          <p className="text-[11px] text-zinc-500">
            Generating a new keypair only affects new images. Back up your current key first.
          </p>
          <button
            type="button"
            disabled={busy}
            onClick={handleRotate}
            className="shrink-0 flex items-center gap-1.5 px-3 py-2 rounded-xl bg-zinc-800 hover:bg-zinc-700 text-xs text-zinc-200"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            New Key
          </button>
        </div>

        {error && <p className="text-xs text-red-400">{error}</p>}
        {success && <p className="text-xs text-emerald-400">{success}</p>}
      </div>
    </div>
  );
}
