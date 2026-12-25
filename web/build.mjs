import { build } from "esbuild";
import { readFile, writeFile, mkdir } from "node:fs/promises";

const result = await build({
  entryPoints: ["src/main.jsx"],
  bundle: true,
  jsx: "automatic",
  write: false,
  outdir: "dist",
  loader: { ".woff2": "dataurl" },
  minify: true,
  legalComments: "inline",
  charset: "utf8",
  target: "es2021",
});
const asset = (ext) =>
  result.outputFiles.find((f) => f.path.endsWith(ext)).text;
const html = `<!doctype html>
<html lang="ru">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>marioML · Обучение</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='%23ed482b' d='M1 15V9h4V5h4V1h6v14z'/%3E%3C/svg%3E">
<style>${asset(".css")}</style></head>
<body><div id="root"></div><script>/*EXPERIMENT*/</script>
<script>${asset(".js").replaceAll(/<\/script/gi, "<\\/script")}</script></body></html>`;
await mkdir("dist", { recursive: true });
await writeFile("dist/index.html", html);
const notices = [];
for (const lib of [
  "react",
  "react-dom",
  "scheduler",
  "lucide-react",
  "@fontsource-variable/inter",
]) {
  notices.push(
    lib + "\n" + (await readFile(`node_modules/${lib}/LICENSE`, "utf8")),
  );
}
await writeFile("dist/LICENSES.txt", notices.join("\n\n"));
