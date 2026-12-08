import fs from 'node:fs';
import { validateBytes } from 'gltf-validator';

const glbPath = process.argv[2];
if (!glbPath) {
  console.error('Usage: node validate_glb.mjs <path/to/model.glb>');
  process.exit(1);
}

const data = fs.readFileSync(glbPath);
const report = await validateBytes(new Uint8Array(data));
const summary = {
  valid: report.issues.numErrors === 0,
  numErrors: report.issues.numErrors,
  numWarnings: report.issues.numWarnings,
  numInfos: report.issues.numInfos,
  errors: report.issues.messages.filter((m) => m.severity === 0),
  warnings: report.issues.messages.filter((m) => m.severity === 1).slice(0, 10),
  info: report.info,
};
console.log(JSON.stringify(summary, null, 2));
if (report.issues.numErrors > 0) process.exit(2);
