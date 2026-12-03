import { useCallback, useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'
import Button from '@mui/material/Button'
import CircularProgress from '@mui/material/CircularProgress'
import ReplayOutlinedIcon from '@mui/icons-material/ReplayOutlined'
import SendOutlinedIcon from '@mui/icons-material/SendOutlined'
import { api, ApiError } from '../api/client'
import type { WalkerBox } from '../api/client'
import duckLooking from '../assets/duck_looking.png'
import duckNoGem from '../assets/duckNoGem_web.webp'

// The phone's camera page. The green rectangle is drawn over the picture, never into the video, so
// the clip that is sent is what the camera saw.

const MAX_SECONDS = 15 // the server reads the first 18 s at most
const GOOD_SECONDS = 3
const PREVIEW_SIZE = 640 // longest side of the pictures sent to find the walker (YOLO's own input size)
const PREVIEW_GAP_MS = 25 // pause between one answer and the next picture
const BOX_MISSES = 3 // answers without a walker before the rectangle goes, so it doesn't flicker

// MP4 first: iPhones only make MP4, and every player knows it.
const FORMATS = ['video/mp4;codecs=avc1.42E01F', 'video/mp4', 'video/webm;codecs=vp8', 'video/webm']

type Phase = 'starting' | 'ready' | 'recording' | 'review' | 'sending' | 'sent'

interface Take {
  file: File
  url: string
  seconds: number
  seen: number // share of the preview pictures with a walker in them, 0..1
}

function cameraProblem(e: unknown) {
  const name = e instanceof DOMException ? e.name : ''
  if (name === 'NotAllowedError') {
    return 'Swalker needs the camera to film the walk. Allow it in the browser settings for this page, then reload.'
  }
  if (name === 'NotFoundError') return 'No camera was found on this device.'
  if (name === 'NotReadableError') return 'The camera is in use by another app. Close it, then reload.'
  return "The camera couldn't be opened."
}

function clipFile(chunks: Blob[], mimeType: string) {
  const type = mimeType.split(';')[0]
  const now = new Date()
  const time = [now.getHours(), now.getMinutes(), now.getSeconds()].map((n) => String(n).padStart(2, '0')).join('-')
  return new File(chunks, `phone_walk_${time}.${type === 'video/webm' ? 'webm' : 'mp4'}`, { type })
}

const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

export default function Film() {
  const { captureId = '' } = useParams()
  const videoRef = useRef<HTMLVideoElement>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const seenRef = useRef({ pictures: 0, withWalker: 0 })

  const [phase, setPhase] = useState<Phase>('starting')
  const [fatal, setFatal] = useState<string | null>(null) // nothing more to do on this page
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [ratio, setRatio] = useState(16 / 9)
  const [box, setBox] = useState<WalkerBox | null>(null)
  const [offline, setOffline] = useState(false)
  const [seconds, setSeconds] = useState(0)
  const [take, setTake] = useState<Take | null>(null)
  const [sendError, setSendError] = useState<string | null>(null)

  // Tell the PC the phone is here, then open the camera.
  useEffect(() => {
    let live = true
    let opened: MediaStream | null = null
    const open = async () => {
      try {
        const { status } = await api.tellCapture(captureId, 'connected')
        if (!live) return
        if (status === 'received') return setPhase('sent') // the page was reloaded after sending
      } catch (e) {
        if (live) setFatal(e instanceof ApiError ? e.message : 'Something went wrong.')
        return
      }
      if (!navigator.mediaDevices || typeof MediaRecorder === 'undefined') {
        return setFatal("This browser can't film here. Open the link in Chrome or Safari, with https:// in front.")
      }
      try {
        opened = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },
        })
      } catch (e) {
        if (live) setFatal(cameraProblem(e))
        return
      }
      if (!live) return opened.getTracks().forEach((t) => t.stop())
      // The camera can be taken away (another app, a phone call).
      opened.getVideoTracks()[0].addEventListener('ended', () => live && setFatal('The camera was closed. Reload to film again.'))
      setStream(opened)
      setPhase('ready')
    }
    void open()
    return () => {
      live = false
      opened?.getTracks().forEach((t) => t.stop())
    }
  }, [captureId])

  const filming = phase === 'ready' || phase === 'recording'
  const reviewing = phase === 'review' || phase === 'sending'

  // Also when a take is thrown away and the live picture comes back.
  useEffect(() => {
    if (filming && videoRef.current) videoRef.current.srcObject = stream
  }, [filming, stream])

  // Send small pictures, one at a time, and draw the rectangle where the server finds the walker.
  useEffect(() => {
    if (!filming) return
    let live = true
    const canvas = document.createElement('canvas')

    const takePicture = async (): Promise<Blob | null> => {
      const video = videoRef.current
      if (!video || video.videoWidth === 0) return null
      const scale = Math.min(1, PREVIEW_SIZE / Math.max(video.videoWidth, video.videoHeight))
      canvas.width = Math.round(video.videoWidth * scale)
      canvas.height = Math.round(video.videoHeight * scale)
      canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height)
      return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.6))
    }

    const watch = async () => {
      let misses = 0
      while (live) {
        const picture = await takePicture()
        if (!live) return
        if (!picture) {
          await pause(100)
          continue
        }
        try {
          const answer = await api.findWalker(captureId, picture)
          if (!live) return
          misses = answer.box ? 0 : misses + 1
          if (answer.box || misses >= BOX_MISSES) setBox(answer.box)
          seenRef.current.pictures += 1
          if (answer.box) seenRef.current.withWalker += 1
          setOffline(false)
          await pause(PREVIEW_GAP_MS)
        } catch (e) {
          if (!live) return
          if (e instanceof ApiError && e.code === 'capture_expired') return setFatal(e.message)
          // Filming works without the rectangle, so just say it is missing and keep trying.
          setBox(null)
          setOffline(true)
          await pause(1000)
        }
      }
    }
    void watch()
    return () => {
      live = false
    }
  }, [filming, captureId])

  const stop = useCallback(() => {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
  }, [])

  // The timer, and the automatic stop.
  useEffect(() => {
    if (phase !== 'recording') return
    const start = performance.now()
    const id = window.setInterval(() => {
      const elapsed = (performance.now() - start) / 1000
      setSeconds(elapsed)
      if (elapsed >= MAX_SECONDS) stop()
    }, 100)
    return () => window.clearInterval(id)
  }, [phase, stop])

  const record = () => {
    if (!stream) return
    const mimeType = FORMATS.find((f) => MediaRecorder.isTypeSupported(f))
    const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 6_000_000 })
    const chunks: Blob[] = []
    const startedAt = performance.now()
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data)
    }
    recorder.onstop = () => {
      const file = clipFile(chunks, recorder.mimeType || mimeType || 'video/mp4')
      const { pictures, withWalker } = seenRef.current
      setTake({
        file,
        url: URL.createObjectURL(file),
        seconds: (performance.now() - startedAt) / 1000,
        seen: pictures > 0 ? withWalker / pictures : 1,
      })
      setBox(null)
      setPhase('review')
    }
    recorderRef.current = recorder
    seenRef.current = { pictures: 0, withWalker: 0 }
    setSeconds(0)
    setSendError(null)
    recorder.start()
    setPhase('recording')
    api.tellCapture(captureId, 'recording').catch(() => {}) // filming goes on without it
  }

  const retry = () => {
    if (take) URL.revokeObjectURL(take.url)
    setTake(null)
    setSendError(null)
    setPhase('ready')
    api.tellCapture(captureId, 'connected').catch(() => {})
  }

  const send = async () => {
    if (!take) return
    setPhase('sending')
    setSendError(null)
    try {
      await api.sendClip(captureId, take.file)
    } catch (e) {
      // already_sent: the clip arrived but the answer got lost on the way back.
      if (!(e instanceof ApiError && e.code === 'already_sent')) {
        setSendError(e instanceof Error ? e.message : 'Sending failed.')
        setPhase('review')
        return
      }
    }
    stream?.getTracks().forEach((t) => t.stop())
    setPhase('sent')
  }

  if (fatal || phase === 'sent') {
    return (
      <main className="page-film-content">
        <div className="film-message" role={fatal ? 'alert' : 'status'}>
          <img src={fatal ? duckNoGem : duckLooking} alt="" />
          <h1>{fatal ? 'The trail went cold' : 'Clue sent'}</h1>
          <p>{fatal ?? 'The detective is on it. Look at the computer for the verdict.'}</p>
        </div>
      </main>
    )
  }

  return (
    <main className="page-film-content">
      <div className="film-stage">
        <div className="film-view" style={{ '--ratio': ratio } as React.CSSProperties}>
          {reviewing && take ? (
            <video key="take" src={take.url} autoPlay loop muted playsInline />
          ) : (
            <video
              key="live"
              ref={videoRef}
              autoPlay
              muted
              playsInline
              onResize={(e) => {
                const { videoWidth: w, videoHeight: h } = e.currentTarget
                if (w && h) setRatio(w / h)
              }}
            />
          )}
          {filming && box && (
            <div
              className="film-box"
              style={{
                left: `${box[0] * 100}%`,
                top: `${box[1] * 100}%`,
                width: `${(box[2] - box[0]) * 100}%`,
                height: `${(box[3] - box[1]) * 100}%`,
              }}
            />
          )}
        </div>
        {filming && (
          <p className={box ? 'film-tag film-tag-found' : 'film-tag'}>
            {offline ? 'Lost the computer, trying again…' : box ? 'Walker in sight' : 'No one in view yet'}
          </p>
        )}
      </div>

      <div className="film-controls">
        {phase === 'starting' && (
          <>
            <CircularProgress size={28} />
            <p>Opening the camera…</p>
          </>
        )}
        {filming && (
          <>
            {phase === 'recording' ? (
              <p className="film-time">
                {seconds.toFixed(1)} / {MAX_SECONDS} s
              </p>
            ) : (
              <p>Hold the phone sideways and still. Film from the side, whole body in view, 3 to 5 seconds of walking.</p>
            )}
            <button
              type="button"
              className={phase === 'recording' ? 'film-record is-recording' : 'film-record'}
              onClick={phase === 'recording' ? stop : record}
              aria-label={phase === 'recording' ? 'Stop filming' : 'Start filming'}
            />
          </>
        )}
        {reviewing && take && (
          <>
            {sendError ? (
              <p className="film-problem" role="alert">
                {sendError}
              </p>
            ) : take.seconds < GOOD_SECONDS ? (
              <p className="film-problem">Only {take.seconds.toFixed(1)} s. 3 to 5 seconds of walking works best.</p>
            ) : take.seen < 0.5 ? (
              <p className="film-problem">The walker was out of view for much of this clip.</p>
            ) : (
              <p>Send this clip, or film it again?</p>
            )}
            <div className="film-buttons">
              <Button
                variant="outlined"
                startIcon={<ReplayOutlinedIcon />}
                onClick={retry}
                disabled={phase === 'sending'}
                sx={{ borderRadius: '999px', px: 3, py: 1.25 }}
              >
                Retry
              </Button>
              <Button
                variant="contained"
                startIcon={phase === 'sending' ? <CircularProgress size={18} color="inherit" /> : <SendOutlinedIcon />}
                onClick={() => void send()}
                disabled={phase === 'sending'}
                sx={{ borderRadius: '999px', px: 3, py: 1.25 }}
              >
                {phase === 'sending' ? 'Sending…' : 'Send'}
              </Button>
            </div>
          </>
        )}
      </div>
    </main>
  )
}
