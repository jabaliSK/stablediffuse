import nacl from 'tweetnacl';

const SK_STORAGE_KEY = 'stablediffuse_vault_sk';
const PK_STORAGE_KEY = 'stablediffuse_vault_pk';

// In-memory cache of decrypted blob URLs keyed by encrypted file URL
const decryptedUrlCache = new Map<string, string>();
const inFlightDecrypts = new Map<string, Promise<string>>();

export function uint8ToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export function base64ToUint8(b64: string): Uint8Array {
  const binary = atob(b64.trim());
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function getVaultSecretKey(): string | null {
  return localStorage.getItem(SK_STORAGE_KEY);
}

export function getVaultPublicKey(): string | null {
  return localStorage.getItem(PK_STORAGE_KEY);
}

export function generateVaultKeypair(): { publicKey: string; secretKey: string } {
  const kp = nacl.box.keyPair();
  const publicKey = uint8ToBase64(kp.publicKey);
  const secretKey = uint8ToBase64(kp.secretKey);
  localStorage.setItem(SK_STORAGE_KEY, secretKey);
  localStorage.setItem(PK_STORAGE_KEY, publicKey);
  clearDecryptedCache();
  return { publicKey, secretKey };
}

export function importVaultSecretKey(secretKeyB64: string): { publicKey: string; secretKey: string } {
  const skBytes = base64ToUint8(secretKeyB64);
  if (skBytes.length !== nacl.box.secretKeyLength) {
    throw new Error(`Invalid private key length (expected ${nacl.box.secretKeyLength} bytes)`);
  }
  const kp = nacl.box.keyPair.fromSecretKey(skBytes);
  const publicKey = uint8ToBase64(kp.publicKey);
  const secretKey = uint8ToBase64(kp.secretKey);
  localStorage.setItem(SK_STORAGE_KEY, secretKey);
  localStorage.setItem(PK_STORAGE_KEY, publicKey);
  clearDecryptedCache();
  return { publicKey, secretKey };
}

export function clearDecryptedCache() {
  for (const blobUrl of decryptedUrlCache.values()) {
    if (blobUrl.startsWith('blob:')) {
      URL.revokeObjectURL(blobUrl);
    }
  }
  decryptedUrlCache.clear();
  inFlightDecrypts.clear();
}

export function decryptBytes(encrypted: Uint8Array): Uint8Array | null {
  const skB64 = getVaultSecretKey();
  if (!skB64) return null;
  if (encrypted.length < 32 + nacl.box.nonceLength + 16) return null;

  try {
    const sk = base64ToUint8(skB64);
    const ephemeralPk = encrypted.subarray(0, 32);
    const nonce = encrypted.subarray(32, 32 + nacl.box.nonceLength);
    const ciphertext = encrypted.subarray(32 + nacl.box.nonceLength);
    return nacl.box.open(ciphertext, nonce, ephemeralPk, sk);
  } catch {
    return null;
  }
}

export function decryptBase64Json<T = any>(b64Ciphertext: string): T | null {
  try {
    const encrypted = base64ToUint8(b64Ciphertext);
    const plain = decryptBytes(encrypted);
    if (!plain) return null;
    const text = new TextDecoder().decode(plain);
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

export async function resolveEncryptedImageUrl(url: string): Promise<string> {
  if (!url || !url.endsWith('.enc')) {
    return url;
  }

  const cached = decryptedUrlCache.get(url);
  if (cached) return cached;

  const existingPromise = inFlightDecrypts.get(url);
  if (existingPromise) return existingPromise;

  const promise = (async () => {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      const plain = decryptBytes(new Uint8Array(buf));
      if (!plain) {
        throw new Error('Unable to decrypt image (missing or wrong private key)');
      }
      const blob = new Blob([plain], { type: 'image/png' });
      const blobUrl = URL.createObjectURL(blob);
      decryptedUrlCache.set(url, blobUrl);
      return blobUrl;
    } finally {
      inFlightDecrypts.delete(url);
    }
  })();

  inFlightDecrypts.set(url, promise);
  return promise;
}

export type VaultSyncState =
  | { status: 'unlocked'; pubkey: string }
  | { status: 'needs_key'; serverPubkey: string }
  | { status: 'mismatch'; serverPubkey: string; localPubkey: string }
  | { status: 'offline' };

export async function syncVaultWithServer(apiUrl: string): Promise<VaultSyncState> {
  try {
    const res = await fetch(`${apiUrl}/vault/status`);
    if (!res.ok) return { status: 'offline' };
    const data = await res.json();
    const serverPubkey: string | null = data.pubkey || null;

    let localPk = getVaultPublicKey();
    let localSk = getVaultSecretKey();

    if (!serverPubkey) {
      // Server has no public key yet -> auto-provision from local keypair (or generate one)
      if (!localPk || !localSk) {
        const kp = generateVaultKeypair();
        localPk = kp.publicKey;
      }
      await registerPubkeyOnServer(apiUrl, localPk);
      return { status: 'unlocked', pubkey: localPk };
    }

    if (!localSk || !localPk) {
      return { status: 'needs_key', serverPubkey };
    }

    if (localPk !== serverPubkey) {
      return { status: 'mismatch', serverPubkey, localPubkey: localPk };
    }

    return { status: 'unlocked', pubkey: localPk };
  } catch {
    return { status: 'offline' };
  }
}

export async function registerPubkeyOnServer(apiUrl: string, pubkey: string): Promise<void> {
  const res = await fetch(`${apiUrl}/vault/pubkey`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pubkey }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to register vault public key on server');
  }
}
