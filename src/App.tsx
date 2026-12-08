import { useState, useRef } from 'react'
import * as tf from '@tensorflow/tfjs'
import JSZip from 'jszip'
import './App.css'

type SpeedLevel = { name: string; epochs: number; batchSize: number; quality: string; desc: string }

const LEVELS: SpeedLevel[] = [
  { name: 'Level 1 (Slowest)', epochs: 200, batchSize: 16, quality: 'Highest quality', desc: 'Most tokens per param, best results' },
  { name: 'Level 2', epochs: 100, batchSize: 32, quality: 'High quality', desc: 'Good balance' },
  { name: 'Level 3', epochs: 50, batchSize: 64, quality: 'Medium quality', desc: 'Faster training' },
  { name: 'Level 4', epochs: 25, batchSize: 128, quality: 'Low quality', desc: 'Quick results' },
  { name: 'Level 5 (Fastest)', epochs: 10, batchSize: 256, quality: 'Lowest quality', desc: 'Fastest but few tokens per param' },
]

const IMG_SIZE = 32

interface SavedModel { id: string; name: string; thumb: string; createdAt: number }

export default function App() {
  const [tab, setTab] = useState<'train' | 'gallery' | 'load'>('train')
  const [images, setImages] = useState<string[]>([])
  const [level, setLevel] = useState(2)
  const [training, setTraining] = useState(false)
  const [progress, setProgress] = useState(0)
  const [samples, setSamples] = useState<string[]>([])
  const [modelName, setModelName] = useState('my-gan')
  const [gallery, setGallery] = useState<SavedModel[]>(() => JSON.parse(localStorage.getItem('gan-gallery') || '[]'))
  const [loadedModel, setLoadedModel] = useState<tf.LayersModel | null>(null)
  void loadedModel
  const [loadedSamples, setLoadedSamples] = useState<string[]>([])
  const genRef = useRef<tf.LayersModel | null>(null)
  const discRef = useRef<tf.LayersModel | null>(null)

  async function handleFiles(files: FileList | null) {
    if (!files) return
    const urls: string[] = []
    for (const f of Array.from(files)) {
      if (f.name.endsWith('.zip')) {
        const zip = await JSZip.loadAsync(f)
        for (const name of Object.keys(zip.files)) {
          if (zip.files[name].dir) continue
          if (!/\.(png|jpg|jpeg|webp)$/i.test(name)) continue
          const blob = await zip.files[name].async('blob')
          urls.push(URL.createObjectURL(blob))
        }
      } else if (/\.(png|jpg|jpeg|webp)$/i.test(f.name)) {
        urls.push(URL.createObjectURL(f))
      }
    }
    setImages(prev => [...prev, ...urls])
  }

  function makeGenerator() {
    const model = tf.sequential()
    model.add(tf.layers.dense({ units: 4 * 4 * 256, inputShape: [100], activation: 'relu' }))
    model.add(tf.layers.reshape({ targetShape: [4, 4, 256] }))
    model.add(tf.layers.conv2dTranspose({ filters: 128, kernelSize: 4, strides: 2, padding: 'same', activation: 'relu' }))
    model.add(tf.layers.conv2dTranspose({ filters: 64, kernelSize: 4, strides: 2, padding: 'same', activation: 'relu' }))
    model.add(tf.layers.conv2dTranspose({ filters: 3, kernelSize: 4, strides: 2, padding: 'same', activation: 'tanh' }))
    return model
  }

  function makeDiscriminator() {
    const model = tf.sequential()
    model.add(tf.layers.conv2d({ filters: 64, kernelSize: 4, strides: 2, padding: 'same', inputShape: [IMG_SIZE, IMG_SIZE, 3], activation: 'relu' }))
    model.add(tf.layers.conv2d({ filters: 128, kernelSize: 4, strides: 2, padding: 'same', activation: 'relu' }))
    model.add(tf.layers.flatten())
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }))
    return model
  }

  async function loadImageTensor(url: string): Promise<tf.Tensor3D> {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    await new Promise((res, rej) => { img.onload = () => res(null); img.onerror = rej; img.src = url })
    let t = tf.browser.fromPixels(img).toFloat().div(tf.scalar(127.5)).sub(tf.scalar(1)) as any
    t = tf.image.resizeBilinear(t, [IMG_SIZE, IMG_SIZE])
    return t as tf.Tensor3D
  }

  async function train() {
    if (images.length === 0) { alert('Upload images first'); return }
    setTraining(true); setProgress(0); setSamples([])
    const lvl = LEVELS[level]
    const gen = makeGenerator()
    const disc = makeDiscriminator()
    genRef.current = gen; discRef.current = disc

    const tensors = await Promise.all(images.map(loadImageTensor))
    const dataset = tf.stack(tensors)
    const n = dataset.shape[0] as number

    const gOpt = tf.train.adam(0.0002)
    const dOpt = tf.train.adam(0.0002)

    for (let e = 0; e < lvl.epochs; e++) {
      const bs = Math.min(lvl.batchSize, n)
      for (let b = 0; b < Math.ceil(n / bs); b++) {
        const idx = Array.from({ length: bs }, () => Math.floor(Math.random() * n))
        const realBatch = tf.gather(dataset, idx)
        const noise = tf.randomNormal([bs, 100])
        const fakeBatch = gen.predict(noise) as tf.Tensor

        // train disc
        const dLoss = tf.tidy(() => {
          const realPred = disc.predict(realBatch) as tf.Tensor
          const fakePred = disc.predict(fakeBatch) as tf.Tensor
          const realLoss = tf.losses.sigmoidCrossEntropy(tf.onesLike(realPred), realPred)
          const fakeLoss = tf.losses.sigmoidCrossEntropy(tf.zerosLike(fakePred), fakePred)
          return realLoss.add(fakeLoss)
        })
        await dOpt.minimize(() => {
          const realPred = disc.predict(realBatch) as tf.Tensor
          const fakePred = disc.predict(fakeBatch) as tf.Tensor
          const realLoss = tf.losses.sigmoidCrossEntropy(tf.onesLike(realPred), realPred)
          const fakeLoss = tf.losses.sigmoidCrossEntropy(tf.zerosLike(fakePred), fakePred)
          return realLoss.add(fakeLoss)
        }, true, disc.trainableWeights as any)

        // train gen
        await gOpt.minimize(() => {
          const noise2 = tf.randomNormal([bs, 100])
          const fake = gen.predict(noise2) as tf.Tensor
          const pred = disc.predict(fake) as tf.Tensor
          return tf.losses.sigmoidCrossEntropy(tf.onesLike(pred), pred)
        }, true, gen.trainableWeights as any)

        realBatch.dispose(); fakeBatch.dispose(); dLoss.dispose()
      }
      setProgress(Math.round(((e + 1) / lvl.epochs) * 100))
      if (e % 5 === 0 || e === lvl.epochs - 1) {
        const nz = tf.randomNormal([4, 100])
        const g = gen.predict(nz) as tf.Tensor4D
        const arr = await g.array() as number[][][][]
        const thumbs = arr.map((img) => {
          const c = document.createElement('canvas'); c.width = IMG_SIZE; c.height = IMG_SIZE
          const ctx = c.getContext('2d')!
          const id = ctx.createImageData(IMG_SIZE, IMG_SIZE)
          for (let y = 0; y < IMG_SIZE; y++) for (let x = 0; x < IMG_SIZE; x++) {
            const i = (y * IMG_SIZE + x) * 4
            id.data[i] = Math.round((img[y][x][0] + 1) * 127.5)
            id.data[i + 1] = Math.round((img[y][x][1] + 1) * 127.5)
            id.data[i + 2] = Math.round((img[y][x][2] + 1) * 127.5)
            id.data[i + 3] = 255
          }
          ctx.putImageData(id, 0, 0)
          return c.toDataURL()
        })
        setSamples(thumbs)
        nz.dispose(); g.dispose()
        await tf.nextFrame()
      }
    }
    dataset.dispose()
    setTraining(false)
  }

  async function downloadModel() {
    if (!genRef.current) { alert('Train first'); return }
    await genRef.current.save(`downloads://${modelName}`)
  }

  async function saveToGallery() {
    if (!genRef.current) { alert('Train first'); return }
    const id = crypto.randomUUID()
    const thumb = samples[0] || ''
    // save model to indexeddb
    await genRef.current.save(`indexeddb://${id}`)
    const entry: SavedModel = { id, name: modelName, thumb, createdAt: Date.now() }
    const next = [entry, ...gallery]
    setGallery(next)
    localStorage.setItem('gan-gallery', JSON.stringify(next))
  }

  async function loadModelFile(file: File) {
    const m = await tf.loadLayersModel(URL.createObjectURL(file))
    setLoadedModel(m)
    generateFrom(m)
  }

  async function loadFromGallery(id: string) {
    const m = await tf.loadLayersModel(`indexeddb://${id}`)
    setLoadedModel(m)
    generateFrom(m)
  }

  async function generateFrom(m: tf.LayersModel) {
    const nz = tf.randomNormal([4, 100])
    const g = m.predict(nz) as tf.Tensor4D
    const arr = await g.array() as number[][][][]
    const thumbs = arr.map((img) => {
      const c = document.createElement('canvas'); c.width = IMG_SIZE; c.height = IMG_SIZE
      const ctx = c.getContext('2d')!
      const id = ctx.createImageData(IMG_SIZE, IMG_SIZE)
      for (let y = 0; y < IMG_SIZE; y++) for (let x = 0; x < IMG_SIZE; x++) {
        const i = (y * IMG_SIZE + x) * 4
        id.data[i] = Math.round((img[y][x][0] + 1) * 127.5)
        id.data[i + 1] = Math.round((img[y][x][1] + 1) * 127.5)
        id.data[i + 2] = Math.round((img[y][x][2] + 1) * 127.5)
        id.data[i + 3] = 255
      }
      ctx.putImageData(id, 0, 0)
      return c.toDataURL()
    })
    setLoadedSamples(thumbs)
    nz.dispose(); g.dispose()
  }

  return (
    <div className="container">
      <h1>GAN Trainer</h1>
      <div className="tabs">
        <button className={tab === 'train' ? 'active' : ''} onClick={() => setTab('train')}>Train</button>
        <button className={tab === 'gallery' ? 'active' : ''} onClick={() => setTab('gallery')}>Gallery / Share</button>
        <button className={tab === 'load' ? 'active' : ''} onClick={() => setTab('load')}>Load Model</button>
      </div>

      {tab === 'train' && (
        <div>
          <h2>Upload images (zip or images)</h2>
          <input type="file" multiple accept="image/*,.zip" onChange={e => handleFiles(e.target.files)} />
          <div className="thumbs">
            {images.slice(0, 12).map((u, i) => <img key={i} src={u} width={48} height={48} />)}
            {images.length > 12 && <span>+{images.length - 12} more</span>}
          </div>
          <p>{images.length} images loaded</p>

          <h2>Training speed / quality</h2>
          <select value={level} onChange={e => setLevel(Number(e.target.value))}>
            {LEVELS.map((l, i) => <option key={i} value={i}>{l.name} — {l.quality}</option>)}
          </select>
          <p className="desc">{LEVELS[level].desc}. Epochs: {LEVELS[level].epochs}, batch: {LEVELS[level].batchSize}. Higher levels train faster but use fewer tokens per parameter → lower quality.</p>

          <h2>Model name</h2>
          <input value={modelName} onChange={e => setModelName(e.target.value)} />

          <div className="actions">
            <button onClick={train} disabled={training}>{training ? 'Training...' : 'Start Training'}</button>
            <button onClick={downloadModel} disabled={training}>Download Model</button>
            <button onClick={saveToGallery} disabled={training}>Save to Gallery (share)</button>
          </div>

          {training && <div className="progress"><div style={{ width: progress + '%' }}></div><span>{progress}%</span></div>}

          <h2>Generated samples</h2>
          <div className="thumbs">
            {samples.map((s, i) => <img key={i} src={s} width={64} height={64} />)}
          </div>
        </div>
      )}

      {tab === 'gallery' && (
        <div>
          <h2>Saved / shared models</h2>
          {gallery.length === 0 && <p>No models saved yet.</p>}
          <div className="gallery">
            {gallery.map(g => (
              <div key={g.id} className="card">
                {g.thumb && <img src={g.thumb} width={64} height={64} />}
                <div>{g.name}</div>
                <div className="small">{new Date(g.createdAt).toLocaleString()}</div>
                <button onClick={() => loadFromGallery(g.id)}>Load</button>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === 'load' && (
        <div>
          <h2>Load a model file (.json)</h2>
          <input type="file" accept=".json" onChange={e => e.target.files && loadModelFile(e.target.files[0])} />
          <div className="thumbs">
            {loadedSamples.map((s, i) => <img key={i} src={s} width={64} height={64} />)}
          </div>
        </div>
      )}
    </div>
  )
}
