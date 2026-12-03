import { useState } from 'react'
import Button from '@mui/material/Button'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogTitle from '@mui/material/DialogTitle'
import PowerSettingsNewOutlinedIcon from '@mui/icons-material/PowerSettingsNewOutlined'
import { api } from '../../api/client'

// Only the computer Swalker runs on may close it (the phone's server doesn't pass the call on either).
const onThisComputer = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname)

// Closes the whole website: its servers and the terminal windows start.bat opened. Asks first.
export default function ShutdownButton() {
  const [open, setOpen] = useState(false)
  const [phase, setPhase] = useState<'ask' | 'busy' | 'closed'>('ask')
  const [error, setError] = useState<string | null>(null)

  if (!onThisComputer) return null

  const shutDown = async () => {
    setPhase('busy')
    setError(null)
    try {
      await api.shutDown()
      setPhase('closed')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong.')
      setPhase('ask')
    }
  }

  return (
    <>
      <Button
        variant="outlined"
        startIcon={<PowerSettingsNewOutlinedIcon />}
        onClick={() => {
          setError(null)
          setOpen(true)
        }}
        sx={{ borderRadius: '999px', px: 2.5, bgcolor: 'rgba(44, 43, 48, 0.75)' }}
      >
        Shut Down
      </Button>
      <Dialog
        open={open}
        // Once closed there is no website behind the dialog to go back to.
        onClose={() => phase === 'ask' && setOpen(false)}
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
        <DialogTitle sx={{ fontWeight: 700 }}>{phase === 'closed' ? 'Case closed' : 'Shut down Swalker?'}</DialogTitle>
        <DialogContent>
          <p className="archive-dialog-text" role={phase === 'closed' ? 'status' : undefined}>
            {phase === 'closed'
              ? 'Swalker is shutting down and its terminal windows are closing. You can close this tab. To start again, run start.bat.'
              : 'This closes the website and its terminal windows. Everyone in the Archive stays saved. To start again, run start.bat.'}
          </p>
          {error && (
            <p className="archive-dialog-text archive-dialog-error" role="alert">
              {error}
            </p>
          )}
        </DialogContent>
        {phase !== 'closed' && (
          <DialogActions sx={{ px: 3, pb: 2.5 }}>
            <Button onClick={() => setOpen(false)} disabled={phase === 'busy'} sx={{ color: 'var(--muted)' }}>
              Cancel
            </Button>
            <Button
              variant="contained"
              color="error"
              onClick={() => void shutDown()}
              disabled={phase === 'busy'}
              sx={{ borderRadius: '999px', px: 3 }}
            >
              {phase === 'busy' ? 'Shutting down…' : 'Shut down'}
            </Button>
          </DialogActions>
        )}
      </Dialog>
    </>
  )
}
