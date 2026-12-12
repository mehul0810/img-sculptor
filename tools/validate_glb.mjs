import { fileURLToPath } from 'node:url';

process.argv[3] = fileURLToPath(new URL('.', import.meta.url));
await import('../src/img_sculptor/resources/validate_glb.mjs');
