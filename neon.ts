import { defineConfig } from "@neon/config/v1";

export default defineConfig({
  buckets: { "review-files": {} }, // private: only the function can read/write
  functions: {
    reviews: { name: "review widget api", source: "api/index.js" },
  },
});
