#!/usr/bin/env node
/**
 * mouselens · Zero-Dependency Self-Contained VS Code `.vsix` Packager
 * Packages `packages/vscode` + embedded `runtime/core` & `runtime/viz` into a standard
 * OPC ZIP `.vsix` archive (`dist/mouselens-vscode-<version>.vsix`) with zero external deps.
 *
 * Usage: node scripts/package-vsix.mjs [--out <path.vsix>]
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const VSCODE_DIR = path.join(ROOT, 'packages', 'vscode');
const CORE_DIR = path.join(ROOT, 'packages', 'core');
const VIZ_DIR = path.join(ROOT, 'packages', 'viz');

// ---------------------------------------------------------------------------
// IEEE 802.3 CRC-32 (shared by PNG chunks & PKZIP records)
// ---------------------------------------------------------------------------
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}

// ---------------------------------------------------------------------------
// Crisp 128x128 RGBA PNG Icon Generator (zero dependencies)
// ---------------------------------------------------------------------------
function makePngChunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

export function generateIconPng() {
  const W = 128, H = 128;
  const rgba = Buffer.alloc(W * H * 4);

  const setPx = (x, y, r, g, b, a = 255) => {
    if (x < 0 || y < 0 || x >= W || y >= H) return;
    const i = (y * W + x) * 4;
    if (a < 255 && rgba[i + 3] > 0) {
      const al = a / 255;
      rgba[i] = Math.round(r * al + rgba[i] * (1 - al));
      rgba[i + 1] = Math.round(g * al + rgba[i + 1] * (1 - al));
      rgba[i + 2] = Math.round(b * al + rgba[i + 2] * (1 - al));
      rgba[i + 3] = 255;
    } else {
      rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = a;
    }
  };

  // Rounded deep-navy tile background (#13294B) with subtle border (#1E3A5F)
  const rad = 24;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dx = Math.max(rad - x, 0, x - (W - 1 - rad));
      const dy = Math.max(rad - y, 0, y - (H - 1 - rad));
      const d = Math.hypot(dx, dy);
      if (d <= rad) {
        const edge = d > rad - 2.2;
        setPx(x, y, edge ? 30 : 19, edge ? 58 : 41, edge ? 95 : 75, 255);
      }
    }
  }

  // Magnifying glass lens ring (center 56,56, radius 32, stroke 7px) in teal (#2DD4BF)
  const cx = 56, cy = 56, R = 32;
  for (let y = 14; y <= 98; y++) {
    for (let x = 14; x <= 98; x++) {
      const d = Math.hypot(x - cx, y - cy);
      if (d <= R - 3.5) {
        setPx(x, y, 13, 51, 49, 220); // subtle teal-fill interior
      }
      const ringDist = Math.abs(d - R);
      if (ringDist <= 3.8) {
        const alpha = ringDist > 2.8 ? Math.round((3.8 - ringDist) * 255) : 255;
        setPx(x, y, 45, 212, 191, alpha);
      }
    }
  }

  // Magnifying glass handle (79,79 -> 104,104) in sky-blue (#38BDF8)
  for (let t = 0; t <= 1; t += 0.01) {
    const hx = 79 + 25 * t;
    const hy = 79 + 25 * t;
    for (let dy = -5; dy <= 5; dy++) {
      for (let dx = -5; dx <= 5; dx++) {
        if (dx * dx + dy * dy <= 22) setPx(Math.round(hx + dx), Math.round(hy + dy), 56, 189, 248, 255);
      }
    }
  }

  // 4 SIMD/Warp lane dots inside lens (3 teal active + 1 orange bottleneck accent)
  const dots = [
    [38, 56, 45, 212, 191],
    [50, 56, 45, 212, 191],
    [62, 56, 45, 212, 191],
    [74, 56, 251, 146, 60]
  ];
  for (const [dx0, dy0, r, g, b] of dots) {
    for (let dy = -5; dy <= 5; dy++) {
      for (let dx = -5; dx <= 5; dx++) {
        if (dx * dx + dy * dy <= 20) setPx(dx0 + dx, dy0 + dy, r, g, b, 255);
      }
    }
  }

  const rawScanlines = Buffer.alloc(H * (1 + W * 4));
  for (let y = 0; y < H; y++) {
    const rowStart = y * (1 + W * 4);
    rawScanlines[rowStart] = 0; // filter type None
    rgba.copy(rawScanlines, rowStart + 1, y * W * 4, (y + 1) * W * 4);
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(W, 0);
  ihdr.writeUInt32BE(H, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;

  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', zlib.deflateSync(rawScanlines, { level: 9 })),
    makePngChunk('IEND', Buffer.alloc(0))
  ]);
}

// ---------------------------------------------------------------------------
// Standard PKZIP Builder (DEFLATE + UTF-8 flags, POSIX forward slashes)
// ---------------------------------------------------------------------------
function createZipBuffer(entries) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  const dosTime = 0;
  const dosDate = ((2026 - 1980) << 9) | (12 << 5) | 11;

  for (const { zipPath, data } of entries) {
    const nameBuf = Buffer.from(zipPath.replace(/\\/g, '/'), 'utf8');
    const rawBuf = Buffer.isBuffer(data) ? data : Buffer.from(data, 'utf8');
    const compBuf = zlib.deflateRawSync(rawBuf, { level: 9 });
    const crc = crc32(rawBuf);

    const localHdr = Buffer.alloc(30);
    localHdr.writeUInt32LE(0x04034B50, 0); // local file header sig
    localHdr.writeUInt16LE(20, 4);         // version needed (2.0)
    localHdr.writeUInt16LE(0x0800, 6);     // UTF-8 filename flag
    localHdr.writeUInt16LE(8, 8);          // method: DEFLATE
    localHdr.writeUInt16LE(dosTime, 10);
    localHdr.writeUInt16LE(dosDate, 12);
    localHdr.writeUInt32LE(crc, 14);
    localHdr.writeUInt32LE(compBuf.length, 18);
    localHdr.writeUInt32LE(rawBuf.length, 22);
    localHdr.writeUInt16LE(nameBuf.length, 26);
    localHdr.writeUInt16LE(0, 28);

    localParts.push(localHdr, nameBuf, compBuf);

    const centralHdr = Buffer.alloc(46);
    centralHdr.writeUInt32LE(0x02014B50, 0); // central dir sig
    centralHdr.writeUInt16LE(20, 4);         // version made by
    centralHdr.writeUInt16LE(20, 6);         // version needed
    centralHdr.writeUInt16LE(0x0800, 8);     // UTF-8 flag
    centralHdr.writeUInt16LE(8, 10);         // DEFLATE
    centralHdr.writeUInt16LE(dosTime, 12);
    centralHdr.writeUInt16LE(dosDate, 14);
    centralHdr.writeUInt32LE(crc, 16);
    centralHdr.writeUInt32LE(compBuf.length, 20);
    centralHdr.writeUInt32LE(rawBuf.length, 24);
    centralHdr.writeUInt16LE(nameBuf.length, 28);
    centralHdr.writeUInt16LE(0, 30);         // extra len
    centralHdr.writeUInt16LE(0, 32);         // comment len
    centralHdr.writeUInt16LE(0, 34);         // disk start
    centralHdr.writeUInt16LE(0, 36);         // internal attrs
    centralHdr.writeUInt32LE(0, 38);         // external attrs
    centralHdr.writeUInt32LE(offset, 42);    // local header offset

    centralParts.push(centralHdr, nameBuf);
    offset += localHdr.length + nameBuf.length + compBuf.length;
  }

  const centralBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054B50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralBuf, eocd]);
}

function walkFiles(dir, relPrefix = '') {
  const out = [];
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const abs = path.join(dir, ent.name);
    const rel = relPrefix ? `${relPrefix}/${ent.name}` : ent.name;
    if (ent.isDirectory()) out.push(...walkFiles(abs, rel));
    else out.push({ abs, rel });
  }
  return out;
}

function escXml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

export function buildVsix({ outPath = null } = {}) {
  const pkg = JSON.parse(fs.readFileSync(path.join(VSCODE_DIR, 'package.json'), 'utf8'));
  const iconPngPath = path.join(VSCODE_DIR, 'media', 'icon.png');
  const iconPngBuf = generateIconPng();
  fs.writeFileSync(iconPngPath, iconPngBuf);

  const contentTypesXml = `<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".mjs" ContentType="application/javascript"/>
  <Default Extension=".md" ContentType="text/markdown"/>
  <Default Extension=".svg" ContentType="image/svg+xml"/>
  <Default Extension=".png" ContentType="image/png"/>
  <Default Extension=".txt" ContentType="text/plain"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
</Types>
`;

  const manifestXml = `<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="${escXml(pkg.name)}" Version="${escXml(pkg.version)}" Publisher="${escXml(pkg.publisher)}"/>
    <DisplayName>${escXml(pkg.displayName || pkg.name)}</DisplayName>
    <Description xml:space="preserve">${escXml(pkg.description || '')}</Description>
    <Tags>${escXml((pkg.keywords || []).join(','))}</Tags>
    <Categories>${escXml((pkg.categories || []).join(','))}</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="${escXml(pkg.engines?.vscode || '^1.85.0')}"/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value=""/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value=""/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="${escXml((pkg.extensionKind || ['workspace']).join(','))}"/>
    </Properties>
    <License>extension/LICENSE</License>
    <Icon>extension/media/icon.png</Icon>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Content.License" Path="extension/LICENSE" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Icons.Default" Path="extension/media/icon.png" Addressable="true"/>
  </Assets>
</PackageManifest>
`;

  const entries = [
    { zipPath: '[Content_Types].xml', data: contentTypesXml },
    { zipPath: 'extension.vsixmanifest', data: manifestXml }
  ];

  // 1. Extension own files (excluding dev `.vscode/`, `.vscodeignore`, `runtime/`)
  const extFiles = [
    'package.json',
    'README.md',
    'LICENSE',
    'media/icon.svg',
    'media/icon.png',
    'src/extension.js'
  ];
  for (const rel of extFiles) {
    entries.push({
      zipPath: `extension/${rel}`,
      data: fs.readFileSync(path.join(VSCODE_DIR, rel))
    });
  }

  // 2. Embed self-contained `runtime/core/**` and `runtime/viz/**`
  for (const f of walkFiles(CORE_DIR)) {
    entries.push({
      zipPath: `extension/runtime/core/${f.rel}`,
      data: fs.readFileSync(f.abs)
    });
  }
  for (const f of walkFiles(VIZ_DIR)) {
    entries.push({
      zipPath: `extension/runtime/viz/${f.rel}`,
      data: fs.readFileSync(f.abs)
    });
  }

  const targetOut = outPath || path.join(ROOT, 'dist', `${pkg.name}-${pkg.version}.vsix`);
  fs.mkdirSync(path.dirname(targetOut), { recursive: true });
  const zipBuf = createZipBuffer(entries);
  fs.writeFileSync(targetOut, zipBuf);

  return {
    outPath: targetOut,
    version: pkg.version,
    sizeBytes: zipBuf.length,
    files: entries.map(e => e.zipPath)
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const outIdx = process.argv.indexOf('--out');
  const outArg = outIdx !== -1 && process.argv[outIdx + 1] ? path.resolve(process.argv[outIdx + 1]) : null;
  const info = buildVsix({ outPath: outArg });
  console.log(`Built VSIX: ${info.outPath} (${(info.sizeBytes / 1024).toFixed(1)} KB, ${info.files.length} entries)`);
}
