// Compatibility entry point for node server/index.js.
const { execFileSync } = require('node:child_process');
execFileSync(process.execPath, [require.resolve('typescript/bin/tsc'), '-p', __dirname], { stdio: 'inherit' });
require('./dist/server/src/index.js');
