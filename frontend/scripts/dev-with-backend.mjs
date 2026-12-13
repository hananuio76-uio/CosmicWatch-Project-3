
import { spawn } from "node:child_process";
import path from "node:path";
import process from "node:process";

const frontendRoot = process.cwd();
const backendRoot = path.resolve(frontendRoot, "..");

const pythonPath = path.join(
  backendRoot,
  ".venv",
  "Scripts",
  "python.exe"
);

const backend = spawn(
  pythonPath,
  [
    "-m",
    "uvicorn",
    "src.api.main:app",
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--reload"
  ],
  {
    cwd: backendRoot,
    stdio: "inherit",
    shell: false
  }
);

let frontend;

function stopProcesses() {
  if (backend && !backend.killed) backend.kill();
  if (frontend && !frontend.killed) frontend.kill();
}

process.on("SIGINT", stopProcesses);
process.on("SIGTERM", stopProcesses);

backend.on("error", (error) => {
  console.error("Failed to start FastAPI:", error.message);
  stopProcesses();
  process.exit(1);
});

backend.on("exit", (code) => {
  if (code !== 0 && code !== null) {
    console.error(`FastAPI stopped with exit code ${code}`);
    stopProcesses();
    process.exit(1);
  }
});

async function waitForBackend() {
  console.log("\nStarting CosmicWatch FastAPI backend...");

  for (let attempt = 1; attempt <= 60; attempt++) {
    if (backend.exitCode !== null) {
      throw new Error("FastAPI stopped before becoming ready.");
    }

    try {
      const response = await fetch("http://127.0.0.1:8000/health");

      if (response.ok) {
        console.log("FastAPI is online.");
        return;
      }
    } catch {
      // Backend is still starting.
    }

    await new Promise((resolve) => setTimeout(resolve, 1000));
  }

  throw new Error("FastAPI did not become ready within 60 seconds.");
}

try {
  await waitForBackend();

  console.log("\nStarting CosmicWatch Next.js dashboard...\n");

  frontend = spawn(
    process.execPath,
    [path.join(frontendRoot, "node_modules", "next", "dist", "bin", "next"), "dev"],
    {
      cwd: frontendRoot,
      stdio: "inherit",
      shell: false
    }
  );

  frontend.on("error", (error) => {
    console.error("Failed to start Next.js:", error.message);
    stopProcesses();
    process.exit(1);
  });

  frontend.on("exit", (code) => {
    stopProcesses();
    process.exit(code ?? 0);
  });
} catch (error) {
  console.error("\nStartup error:", error.message);
  stopProcesses();
  process.exit(1);
}
