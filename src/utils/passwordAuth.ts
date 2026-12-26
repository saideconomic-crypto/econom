const LS_CREDENTIAL_KEY = 'econometrica_access_cred_v1';
const SS_UNLOCKED_KEY = 'econometrica_session_unlocked_v1';

interface StoredCredential {
  salt: string;
  hash: string;
  updatedAt: string;
}

const DEFAULT_CREDENTIAL: StoredCredential = {
  salt: 'ec0n-stud10-v1-salt-94fe5a9e',
  hash: '3c045108e591cea3748591c46740e9d7c2d79fcc5309c5e041a86476690318d7',
  updatedAt: 'initial',
};

function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function sha256Hex(input: string): Promise<string> {
  const data = new TextEncoder().encode(input);
  const digest = await crypto.subtle.digest('SHA-256', data);
  return bytesToHex(new Uint8Array(digest));
}

function generateSalt(): string {
  const arr = new Uint8Array(16);
  crypto.getRandomValues(arr);
  return bytesToHex(arr);
}

function constantTimeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

function readCredential(): StoredCredential {
  try {
    const raw = localStorage.getItem(LS_CREDENTIAL_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as StoredCredential;
      if (parsed?.salt && parsed?.hash) return parsed;
    }
  } catch {
    // ignore storage read errors
  }
  return DEFAULT_CREDENTIAL;
}

export function isSessionUnlocked(): boolean {
  try {
    return sessionStorage.getItem(SS_UNLOCKED_KEY) === '1';
  } catch {
    return false;
  }
}

export function setSessionUnlocked(unlocked: boolean): void {
  try {
    if (unlocked) {
      sessionStorage.setItem(SS_UNLOCKED_KEY, '1');
    } else {
      sessionStorage.removeItem(SS_UNLOCKED_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

export function hasCustomPassword(): boolean {
  return readCredential().updatedAt !== 'initial';
}

export function getCredentialUpdatedAt(): string {
  return readCredential().updatedAt;
}

export async function verifyPassword(candidate: string): Promise<boolean> {
  const cred = readCredential();
  const computed = await sha256Hex(`${cred.salt}:${candidate}`);
  return constantTimeEqual(computed, cred.hash);
}

export async function changePassword(
  currentPassword: string,
  newPassword: string,
  confirmPassword: string
): Promise<{ ok: boolean; error?: string }> {
  if (!currentPassword) {
    return { ok: false, error: 'Enter your current password.' };
  }
  const validCurrent = await verifyPassword(currentPassword);
  if (!validCurrent) {
    return { ok: false, error: 'Current password is incorrect.' };
  }
  if (newPassword.length < 6) {
    return { ok: false, error: 'New password must be at least 6 characters.' };
  }
  if (newPassword !== confirmPassword) {
    return { ok: false, error: 'New password and confirmation do not match.' };
  }
  if (newPassword === currentPassword) {
    return { ok: false, error: 'New password must differ from the current password.' };
  }
  const salt = generateSalt();
  const hash = await sha256Hex(`${salt}:${newPassword}`);
  const nextCred: StoredCredential = {
    salt,
    hash,
    updatedAt: new Date().toISOString(),
  };
  try {
    localStorage.setItem(LS_CREDENTIAL_KEY, JSON.stringify(nextCred));
  } catch {
    return { ok: false, error: 'Unable to save password in browser storage.' };
  }
  return { ok: true };
}
