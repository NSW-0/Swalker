import { useEffect, useState } from 'react'
import { QRCodeSVG } from 'qrcode.react'
import Button from '@mui/material/Button'
import CircularProgress from '@mui/material/CircularProgress'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogTitle from '@mui/material/DialogTitle'
import { api, ApiError } from '../../api/client'
import type { CaptureSession, NewCaptureSession } from '../../api/client'
import type { PhoneClip } from '../../data/clueStore'

const POLL_MS = 700

const STATUS_TEXT: Record<CaptureSession['status'], string> = {
  waiting: 'Waiting for your phone…',
  connected: 'Phone connected. Film the walk.',
  recording: 'Filming. Press Send on the phone when the clip is good.',
  received: 'Clip received.',
}

interface Props {
  onClose: () => void
  onClip: (clip: PhoneClip) => void
}

// Opens a filming session, shows its QR code and waits for the phone's clip. Mounted only while open;
// closing it ends the session, so the phone can't send to it any more.
export default function PhoneCaptureDialog({ onClose, onClip }: Props) {
  const [attempt, setAttempt] = useState(0)
  return (
    <Dialog
      open
      onClose={onClose}
      maxWidth="xs"
      fullWidth
      slotProps={{
        paper: {
          sx: {
            background: 'rgba(54, 53, 58, 0.97)',
            backgroundImage: 'none',
            border: '1px solid var(--border)',
            borderRadius: '12px',
          },
        },
      }}
    >
      <DialogTitle sx={{ fontWeight: 700 }}>Film with your phone</DialogTitle>
      <DialogContent>
        <Session key={attempt} onClip={onClip} />
      </DialogContent>
      <DialogActions sx={{ px: 3, pb: 2.5 }}>
        <Button onClick={() => setAttempt((n) => n + 1)} sx={{ mr: 'auto' }}>
          New QR code
        </Button>
        <Button onClick={onClose} sx={{ color: 'var(--muted)' }}>
          Cancel
        </Button>
      </DialogActions>
    </Dialog>
  )
}

function Session({ onClip }: Pick<Props, 'onClip'>) {
  const [session, setSession] = useState<NewCaptureSession | null>(null)
  const [status, setStatus] = useState<CaptureSession['status']>('waiting')
  const [clip, setClip] = useState<PhoneClip | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let live = true
    let opened: string | null = null
    let timer = 0

    const poll = async (id: string) => {
      try {
        const now = await api.captureStatus(id)
        if (!live) return
        setStatus(now.status)
        if (now.status === 'received' && now.jobId) {
          setClip({ name: now.clipName ?? 'phone clip', jobId: now.jobId })
          return
        }
      } catch (e) {
        if (!live) return
        // Anything else may be a hiccup: the next poll tells.
        if (e instanceof ApiError && e.code === 'capture_expired') {
          setError('This QR code has expired. Show a new one.')
          return
        }
      }
      timer = window.setTimeout(() => void poll(id), POLL_MS)
    }

    api
      .openCapture()
      .then((s) => {
        if (!live) return void api.closeCapture(s.captureId).catch(() => {})
        opened = s.captureId
        setSession(s)
        void poll(s.captureId)
      })
      .catch((e: unknown) => live && setError(e instanceof Error ? e.message : 'Something went wrong.'))

    return () => {
      live = false
      window.clearTimeout(timer)
      if (opened) api.closeCapture(opened).catch(() => {})
    }
  }, [])

  useEffect(() => {
    if (clip) onClip(clip)
  }, [clip, onClip])

  if (error) {
    return (
      <div className="capture-body">
        <p className="capture-problem" role="alert">
          {error}
        </p>
      </div>
    )
  }

  return (
    <div className="capture-body">
      <p>Scan this with your phone's camera. The phone has to be on the same Wi-Fi as this computer.</p>
      <div className={session ? 'capture-qr' : 'capture-qr capture-qr-pending'}>
        {session ? (
          <QRCodeSVG value={session.phoneUrl} size={232} title="QR code that opens the camera page" />
        ) : (
          <CircularProgress size={32} />
        )}
      </div>
      {session && !session.phoneServerUp && (
        <p className="capture-problem" role="alert">
          The phone's server isn't running. Start Swalker with start.bat, or run "npm run phone" in the frontend folder.
        </p>
      )}
      <p className="capture-status" role="status">
        {status !== 'received' && <CircularProgress size={16} />}
        {STATUS_TEXT[status]}
      </p>
      {session && (
        <details className="capture-help">
          <summary>The phone can't open it?</summary>
          <ul>
            <li>
              It warns that the connection isn't private: that is expected, the page comes from this computer. Choose Advanced
              (or Show Details) and continue.
            </li>
            <li>
              Nothing loads: allow Node.js through Windows Firewall on this network. Some Wi-Fi networks, often at
              universities, keep devices apart. Connect this computer to the phone's hotspot instead, then show a new QR code.
            </li>
            <li>
              Or type the address: <code>{session.phoneUrl}</code>
            </li>
          </ul>
        </details>
      )}
    </div>
  )
}
