// Builds an offline single-file copy of a Latent Matter page (three.js bundled in).
// Usage: node build_standalone.mjs [latent_matter_ours_v6.html]  ->  <name>_standalone.html
// Deps (esbuild, three@0.160.0) are installed into %TEMP%\lm_build, never into the project.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {execSync} from 'node:child_process';

const src = path.resolve(process.argv[2] || 'latent_matter_ours_v6.html');
const out = src.replace(/\.html$/, '_standalone.html');
const html = fs.readFileSync(src, 'utf8');

const im = html.match(/<script type="importmap">[\s\S]*?<\/script>\s*/);
const mod = html.match(/<script type="module">([\s\S]*?)<\/script>/);
if (!im || !mod) throw new Error('importmap or module script not found in ' + src);

const work = path.join(os.tmpdir(), 'lm_build');
fs.mkdirSync(work, {recursive: true});
if (!fs.existsSync(path.join(work, 'node_modules', 'esbuild')) || !fs.existsSync(path.join(work, 'node_modules', 'three'))) {
  fs.writeFileSync(path.join(work, 'package.json'), '{"name":"lm_build","private":true}');
  execSync('npm install --no-audit --no-fund three@0.160.0 esbuild', {cwd: work, stdio: 'inherit'});
}
const entry = path.join(work, 'entry.mjs');
fs.writeFileSync(entry, mod[1]);
const esbuild = await import(pathToUrl(path.join(work, 'node_modules', 'esbuild', 'lib', 'main.js')));
const res = await esbuild.build({entryPoints: [entry], bundle: true, minify: true, format: 'esm', write: false, target: 'es2020', legalComments: 'none', absWorkingDir: work});
const js = res.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');

const page = html.replace(im[0], '').replace(mod[0], () => '<script type="module">' + js + '</script>');
fs.writeFileSync(out, page);
console.log('wrote', out, (page.length / 1024).toFixed(0) + ' KB');

function pathToUrl(p) { return 'file:///' + p.replace(/\\/g, '/'); }
