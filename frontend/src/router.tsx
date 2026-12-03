import { createBrowserRouter } from 'react-router-dom'
import RootLayout from './routes/RootLayout'
import Home from './routes/Home'
import Demo from './routes/Demo'
import Archive from './routes/Archive'
import About from './routes/About'
import Verdict from './routes/Verdict'
import Film from './routes/Film'
import NotFound from './routes/NotFound'

export const router = createBrowserRouter([
  {
    path: '/',
    element: <RootLayout />,
    children: [
      { index: true, element: <Home /> },
      { path: 'crime-scene', element: <Demo /> },
      { path: 'crime-scene/verdict', element: <Verdict /> },
      { path: 'archive', element: <Archive /> },
      { path: 'about', element: <About /> },
      { path: '*', element: <NotFound /> },
    ],
  },
  // The phone's camera page, opened by QR code: full screen, no navigation.
  { path: '/film/:captureId', element: <Film /> },
])
