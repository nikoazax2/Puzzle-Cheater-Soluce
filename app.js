/*
Jigsaw Solver - Node.js
But: this is a practical, approachable implementation using OpenCV (opencv4nodejs).
It: - serves a small HTML form to upload 2 images (puzzle full image + piece image)
    - computes the top 3 candidate positions where the piece might fit
    - returns JSON with positions and percentages and three overlay images showing the piece placed

Limitations & assumptions:
 - piece and puzzle are photographed at the same scale (or very close)
 - piece may be rotated; we try multiple rotations
 - complex jigsaw shapes or heavy occlusions may reduce accuracy
 - requires native OpenCV bindings (opencv4nodejs)

Installation (Linux / macOS / Windows with WSL recommended):
 1) Install OpenCV on your system. See opencv4nodejs docs: https://github.com/justadudewhohacks/opencv4nodejs
    On Ubuntu example:
      sudo apt update && sudo apt install -y build-essential cmake pkg-config libjpeg-dev libpng-dev libtiff-dev libavcodec-dev libavformat-dev libswscale-dev libv4l-dev libxvidcore-dev libx264-dev libgtk-3-dev libatlas-base-dev gfortran python3-dev
      # then compile OpenCV (or use package manager/opencv-contrib)

 2) Create project and install npm packages:
    mkdir jigsaw-solver && cd jigsaw-solver
    npm init -y
    npm install express multer opencv4nodejs sharp uuid

 3) Put this file as app.js and run:
    node app.js

 4) Open http://localhost:3000 and upload images.


Notes on algorithm (simple, practical):
 - Use Canny edges on both images to be robust to color differences
 - Try matching the piece edges against the puzzle edges using cv.matchTemplate (TM_CCOEFF_NORMED)
 - Rotate piece at several angles (e.g. every 10 or 15 degrees) to find the best match
 - Keep top N candidate matches; filter near-duplicates
 - Create overlay images showing the piece placed on the puzzle for each candidate

*/

const express = require('express');
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const cv = require('opencv4nodejs');
const sharp = require('sharp');
const { v4: uuidv4 } = require('uuid');

const app = express();
const upload = multer({ dest: 'uploads/' });
const PORT = 3000;

app.use(express.static('public'));

app.get('/', (req, res) => {
  res.send(`
    <h2>Jigsaw Solver - Upload</h2>
    <form method="POST" enctype="multipart/form-data" action="/solve">
      <label>Full puzzle image (photo):</label><br/>
      <input type="file" name="puzzle" accept="image/*" required/><br/><br/>
      <label>Single piece image (photo):</label><br/>
      <input type="file" name="piece" accept="image/*" required/><br/><br/>
      <button type="submit">Upload & Solve</button>
    </form>
  `);
});

// helper: delete files
function safeUnlink(p) {
  try { fs.unlinkSync(p); } catch (e) {}
}

// compute edge map helper
function edgesMat(imgMat) {
  const gray = imgMat.bgrToGray();
  const blurred = gray.gaussianBlur(new cv.Size(5,5), 1.5);
  const edges = blurred.canny(50, 150);
  return edges;
}

// pad/convert to match channels
async function overlayPieceOnPuzzle(puzzlePath, piecePath, outPath, x, y, angle) {
  // We'll use sharp to rotate the piece (preserving alpha) and composite onto puzzle
  // Assume piece has transparent background or we create alpha from mask
  const puzzleBuffer = fs.readFileSync(puzzlePath);
  const pieceBuffer = fs.readFileSync(piecePath);

  // rotate piece
  const rotatedPiece = await sharp(pieceBuffer)
    .rotate(angle, { background: { r: 0, g: 0, b: 0, alpha: 0 } })
    .toBuffer();

  const puzzleMeta = await sharp(puzzleBuffer).metadata();
  const pieceMeta = await sharp(rotatedPiece).metadata();

  // composite
  const composed = await sharp(puzzleBuffer)
    .composite([{ input: rotatedPiece, left: Math.max(0, Math.round(x)), top: Math.max(0, Math.round(y)) }])
    .toBuffer();

  fs.writeFileSync(outPath, composed);
}

app.post('/solve', upload.fields([{ name: 'puzzle', maxCount: 1 }, { name: 'piece', maxCount: 1 }]), async (req, res) => {
  const puzzleFile = req.files['puzzle'] && req.files['puzzle'][0];
  const pieceFile = req.files['piece'] && req.files['piece'][0];
  if (!puzzleFile || !pieceFile) return res.status(400).send('Missing files');

  const puzzlePath = puzzleFile.path;
  const piecePath = pieceFile.path;

  try {
    // read images with OpenCV
    const puzzleMat = cv.imread(puzzlePath);
    const pieceMat = cv.imread(piecePath);

    // Optionally resize piece if it's too big relative to puzzle
    const puzzleArea = puzzleMat.rows * puzzleMat.cols;
    const pieceArea = pieceMat.rows * pieceMat.cols;
    const scaleFactor = Math.sqrt((puzzleArea * 0.01) / (pieceArea + 1)); // aim piece to be ~1% of puzzle
    let pieceMatScaled = pieceMat;
    if (scaleFactor < 0.9 || scaleFactor > 1.1) {
      const newW = Math.max(10, Math.round(pieceMat.cols * scaleFactor));
      const newH = Math.max(10, Math.round(pieceMat.rows * scaleFactor));
      pieceMatScaled = pieceMat.resize(newH, newW);
    }

    // edge images
    const puzzleEdges = edgesMat(puzzleMat);

    // For piece, create mask (non-background) and get edges
    const pieceEdgesOrig = edgesMat(pieceMatScaled);

    // We'll try rotations from 0 to 350 step 10 degrees
    const angles = [];
    for (let a = 0; a < 360; a += 10) angles.push(a);

    const candidates = [];

    for (const angle of angles) {
      // rotate piece edges by angle
      const center = new cv.Point2(pieceEdgesOrig.cols/2, pieceEdgesOrig.rows/2);
      const rotMat = cv.getRotationMatrix2D(center, angle, 1.0);
      const rotatedEdges = pieceEdgesOrig.warpAffine(rotMat, new cv.Size(pieceEdgesOrig.cols, pieceEdgesOrig.rows));

      // ensure rotated template smaller than puzzle
      if (rotatedEdges.rows > puzzleEdges.rows || rotatedEdges.cols > puzzleEdges.cols) continue;

      // matchTemplate
      try {
        const result = puzzleEdges.matchTemplate(rotatedEdges, cv.TM_CCOEFF_NORMED);
        const { maxVal, maxLoc } = result.minMaxLoc();
        candidates.push({ angle, score: maxVal, x: maxLoc.x, y: maxLoc.y, w: rotatedEdges.cols, h: rotatedEdges.rows });
      } catch (e) {
        // matching can fail if sizes not suited
      }
    }

    if (candidates.length === 0) {
      return res.status(500).send('No candidates found. Try better photos or resizing.');
    }

    // sort by score desc
    candidates.sort((a,b) => b.score - a.score);

    // keep top unique positions (filter near duplicates)
    const unique = [];
    for (const c of candidates) {
      const near = unique.find(u => Math.hypot(u.x - c.x, u.y - c.y) < Math.max(10, (c.w + c.h)/8));
      if (!near) unique.push(c);
      if (unique.length >= 10) break;
    }

    const top = unique.slice(0, 10);

    // compute normalized percentages for top 3
    const top3 = top.slice(0,3);
    const scores = top3.map(t => Math.max(0, t.score));
    const sum = scores.reduce((a,b) => a+b, 0) || 1;
    const percentages = scores.map(s => Math.round((s / sum) * 10000)/100); // two decimals

    // create overlays for each top candidate (we'll overlay original piece rotated by angle)
    const outFiles = [];
    for (let i = 0; i < top3.length; i++) {
      const c = top3[i];
      const outName = path.join('public', `out_${uuidv4()}.png`);
      // rotate piece image using sharp and composite
      await overlayPieceOnPuzzle(puzzlePath, piecePath, outName, c.x, c.y, c.angle);
      outFiles.push({ url: '/' + path.basename(outName), x: c.x, y: c.y, angle: c.angle, score: c.score });
    }

    // prepare response HTML including images and JSON
    let html = '<h2>Top 3 candidates</h2>';
    html += '<ol>';
    for (let i = 0; i < outFiles.length; i++) {
      const f = outFiles[i];
      html += `<li>Position: (${f.x}, ${f.y}) — rotation ${f.angle}° — score ${Math.round(f.score*10000)/100}% — probability ${percentages[i]}%<br/><img src="${f.url}" style="max-width:80%;border:1px solid #ccc;margin:8px 0;"/></li>`;
    }
    html += '</ol>';

    html += '<h3>Raw JSON</h3><pre>' + JSON.stringify({ candidates: top3.map((t,i) => ({ x: t.x, y: t.y, angle: t.angle, score: t.score, probability: percentages[i], w: t.w, h: t.h })), images: outFiles.map(f => f.url) }, null, 2) + '</pre>';

    res.send(html);

  } catch (err) {
    console.error(err);
    res.status(500).send('Error processing images: ' + err.message);
  } finally {
    // cleanup uploaded files after a delay (or keep for debugging)
    setTimeout(() => {
      safeUnlink(puzzlePath);
      safeUnlink(piecePath);
    }, 20000);
  }
});

app.listen(PORT, () => console.log(`Jigsaw Solver running on http://localhost:${PORT}`));
      
