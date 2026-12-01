/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState, useEffect, useCallback } from 'react';
import { Routes, Route, Link, useLocation } from 'react-router-dom';
import { motion, AnimatePresence } from 'motion/react';
import { Image as ImageIcon, Grid, Settings, ShieldCheck, AlertTriangle } from 'lucide-react';
import GeneratePage from './pages/GeneratePage';
import GalleryPage from './pages/GalleryPage';
import VaultModal from './components/VaultModal';
import { syncVaultWithServer, VaultSyncState } from './services/vault';
import { API_URL } from './config';

export default function App() {
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [vaultState, setVaultState] = useState<VaultSyncState>({ status: 'offline' });
  const [vaultVersion, setVaultVersion] = useState(0);
  const location = useLocation();

  const refreshVault = useCallback(async () => {
    const state = await syncVaultWithServer(API_URL);
    setVaultState(state);
    setVaultVersion((v) => v + 1);
  }, []);

  useEffect(() => {
    refreshVault();
  }, [refreshVault]);

  const needsKey = vaultState.status === 'needs_key' || vaultState.status === 'mismatch';

  return (
    <div className="flex flex-col h-[100dvh] bg-zinc-950 overflow-hidden">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-4 border-b border-white/5 bg-zinc-950/50 backdrop-blur-md z-10">
        <h1 className="text-xl font-medium tracking-tight text-zinc-100">
          {location.pathname === '/gallery' ? 'Gallery' : 'Create'}
        </h1>
        <button 
          onClick={() => setIsSettingsOpen(true)}
          className="flex items-center gap-2 px-2.5 py-1.5 -mr-2 rounded-full border border-white/10 bg-white/5 hover:bg-white/10 text-zinc-300 transition-colors"
          title="Encryption Vault Settings"
        >
          {vaultState.status === 'unlocked' && (
            <>
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span className="text-[11px] font-medium text-emerald-300">Encrypted</span>
            </>
          )}
          {needsKey && (
            <>
              <AlertTriangle className="w-4 h-4 text-amber-400" />
              <span className="text-[11px] font-medium text-amber-300">Unlock Vault</span>
            </>
          )}
          <Settings className="w-4 h-4 text-zinc-400" />
        </button>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 overflow-hidden relative">
        <AnimatePresence mode="wait">
          <Routes location={location} key={location.pathname}>
            <Route path="/" element={
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.2 }}
                className="absolute inset-0 overflow-y-auto"
              >
                <GeneratePage />
              </motion.div>
            } />
            <Route path="/gallery" element={
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.2 }}
                className="absolute inset-0 overflow-y-auto"
              >
                <GalleryPage key={vaultVersion} />
              </motion.div>
            } />
          </Routes>
        </AnimatePresence>
      </main>

      {/* Bottom Navigation */}
      <nav className="flex items-center justify-around px-6 py-4 border-t border-white/5 bg-zinc-950/80 backdrop-blur-xl pb-safe">
        <Link
          to="/"
          className={`flex flex-col items-center gap-1 transition-colors ${
            location.pathname === '/' ? 'text-indigo-400' : 'text-zinc-500 hover:text-zinc-300'
          }`}
        >
          <ImageIcon className="w-6 h-6" />
          <span className="text-[10px] font-medium uppercase tracking-wider">Generate</span>
        </Link>
        <Link
          to="/gallery"
          className={`flex flex-col items-center gap-1 transition-colors ${
            location.pathname === '/gallery' ? 'text-indigo-400' : 'text-zinc-500 hover:text-zinc-300'
          }`}
        >
          <Grid className="w-6 h-6" />
          <span className="text-[10px] font-medium uppercase tracking-wider">Gallery</span>
        </Link>
      </nav>
      {/* Vault & Encryption Settings Modal */}
      <VaultModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        vaultState={vaultState}
        onVaultUpdated={refreshVault}
      />
    </div>
  );
}
