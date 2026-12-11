#!/usr/bin/env node
/**
 * mouselens · Lockstep SemVer Bumper
 * Synchronizes root `package.json` and `packages/vscode/package.json`.
 * Usage: node scripts/bump-version.mjs <patch|minor|major|x.y.z>
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const TARGETS = [
  path.join(ROOT, 'package.json'),
  path.join(ROOT, 'packages', 'vscode', 'package.json')
];

const arg = process.argv[2];
if (!arg) {
  console.error('Usage: node scripts/bump-version.mjs <patch|minor|major|x.y.z>');
  process.exit(1);
}

const rootPkg = JSON.parse(fs.readFileSync(TARGETS[0], 'utf8'));
const [maj, min, pat] = rootPkg.version.split('.').map(Number);

let next;
if (arg === 'patch') next = `${maj}.${min}.${pat + 1}`;
else if (arg === 'minor') next = `${maj}.${min + 1}.0`;
else if (arg === 'major') next = `${maj + 1}.0.0`;
else if (/^\d+\.\d+\.\d+$/.test(arg)) next = arg;
else {
  console.error(`Invalid version argument: ${arg}`);
  process.exit(1);
}

for (const file of TARGETS) {
  const pkg = JSON.parse(fs.readFileSync(file, 'utf8'));
  pkg.version = next;
  fs.writeFileSync(file, JSON.stringify(pkg, null, 2) + '\n', 'utf8');
}

console.log(`mouselens version bumped: ${rootPkg.version} -> ${next}`);
