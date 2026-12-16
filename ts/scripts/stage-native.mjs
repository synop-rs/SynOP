import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const tsDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(tsDir, "..");

const profile = process.env.SYNOP_PROFILE === "release" ? "release" : "debug";
const libName =
  process.platform === "win32"
    ? "synop_node.dll"
    : process.platform === "darwin"
      ? "libsynop_node.dylib"
      : "libsynop_node.so";

const srcPath = path.join(repoRoot, "target", profile, libName);
const dstPath = path.join(tsDir, "synop_node.node");

if (!fs.existsSync(srcPath)) {
  throw new Error(`Native library not found at ${srcPath}. Run cargo build -p synop-node first.`);
}

fs.copyFileSync(srcPath, dstPath);

// Sync SSOT generated TypeScript opschema
const opsSrc = path.join(repoRoot, "generated", "ts", "synop_opschema.ts");
const opsDst = path.join(tsDir, "src", "_opschema_generated.ts");
fs.copyFileSync(opsSrc, opsDst);

console.log(`[synop-node] Staged ${dstPath} (${fs.statSync(dstPath).size} bytes)`);
console.log(`[synop-node] Synced ${opsDst}`);
