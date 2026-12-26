import React, { useState } from 'react';
import { Eye, EyeOff, KeyRound, Lock, X } from 'lucide-react';
import { changePassword, getCredentialUpdatedAt, hasCustomPassword } from '../utils/passwordAuth';

interface SecurityModalProps {
  open: boolean;
  onClose: () => void;
  onLockNow: () => void;
  onNotify: (msg: string) => void;
}

export const SecurityModal: React.FC<SecurityModalProps> = ({
  open,
  onClose,
  onLockNow,
  onNotify,
}) => {
  const [currentPw, setCurrentPw] = useState('');
  const [newPw, setNewPw] = useState('');
  const [confirmPw, setConfirmPw] = useState('');
  const [showAll, setShowAll] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  if (!open) return null;

  const isCustom = hasCustomPassword();
  const updatedAt = getCredentialUpdatedAt();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const res = await changePassword(currentPw, newPw, confirmPw);
      if (!res.ok) {
        setError(res.error ?? 'Could not update password.');
        return;
      }
      setCurrentPw('');
      setNewPw('');
      setConfirmPw('');
      onNotify('Access password updated successfully.');
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-xl border border-slate-200 bg-white p-6 shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-3 border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-md bg-blue-900 text-white">
              <KeyRound className="h-4 w-4" />
            </div>
            <div>
              <h2 className="font-display text-sm font-bold text-slate-900">
                Access Password & Lock
              </h2>
              <p className="text-[11px] text-slate-500">
                {isCustom
                  ? `Custom password saved ${new Date(updatedAt).toLocaleDateString()}`
                  : 'Using initial access password'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3.5">
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Current Password</span>
            <input
              type={showAll ? 'text' : 'password'}
              value={currentPw}
              onChange={(e) => {
                setCurrentPw(e.target.value);
                if (error) setError(null);
              }}
              autoComplete="current-password"
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-900 focus:outline-none"
            />
          </label>

          <label className="block text-xs">
            <span className="font-medium text-slate-700">New Password (min 6 characters)</span>
            <input
              type={showAll ? 'text' : 'password'}
              value={newPw}
              onChange={(e) => {
                setNewPw(e.target.value);
                if (error) setError(null);
              }}
              autoComplete="new-password"
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-900 focus:outline-none"
            />
          </label>

          <label className="block text-xs">
            <span className="font-medium text-slate-700">Confirm New Password</span>
            <input
              type={showAll ? 'text' : 'password'}
              value={confirmPw}
              onChange={(e) => {
                setConfirmPw(e.target.value);
                if (error) setError(null);
              }}
              autoComplete="new-password"
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-900 focus:outline-none"
            />
          </label>

          <button
            type="button"
            onClick={() => setShowAll((s) => !s)}
            className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-500 hover:text-slate-800"
          >
            {showAll ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            {showAll ? 'Hide passwords' : 'Show passwords'}
          </button>

          {error && (
            <div
              role="alert"
              className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
            >
              {error}
            </div>
          )}

          <p className="text-[11px] leading-relaxed text-slate-500">
            Stored as a salted SHA-256 hash in this browser. Changes apply to this browser only.
          </p>

          <div className="flex items-center justify-between gap-2 border-t border-slate-200 pt-3">
            <button
              type="button"
              onClick={() => {
                onClose();
                onLockNow();
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
            >
              <Lock className="h-3.5 w-3.5" />
              Lock Now
            </button>
            <button
              type="submit"
              disabled={saving}
              className="rounded-md bg-blue-900 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-60 whitespace-nowrap"
            >
              {saving ? 'Saving…' : 'Update Password'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
