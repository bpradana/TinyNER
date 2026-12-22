import { defineConfig } from "@playwright/test";
export default defineConfig({
  webServer: {
    command: "npx vite preview --base=/tinyner/ --host 127.0.0.1 --port 4173",
    url: "http://127.0.0.1:4173/tinyner/",
  },
  use: {
    baseURL: "http://127.0.0.1:4173/tinyner/",
    launchOptions: { executablePath: process.env.CHROME_BIN },
  },
  timeout: 120000,
});
