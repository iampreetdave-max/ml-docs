// POST /  (multipart form: message, page, files[]) -> row in `reviews` + files in the private `review-files` bucket.
import { attachDatabasePool } from "@neon/functions";
import { S3Client, PutObjectCommand } from "@aws-sdk/client-s3";
import pg from "pg";

const pool = new pg.Pool({ connectionString: process.env.DATABASE_URL, max: 5 });
attachDatabasePool(pool);
const s3 = new S3Client({ forcePathStyle: true }); // creds, endpoint, region come from Neon's injected AWS_* env

const BUCKET = "review-files";
const MAX_TEXT = 50_000; // characters
const MAX_FILES = 10;
const MAX_BYTES = 25 * 1024 * 1024; // all attachments together

const reply = (status, body) =>
  Response.json(body, { status, headers: { "Access-Control-Allow-Origin": "*" } });

export default {
  async fetch(req) {
    if (req.method !== "POST") return reply(405, { error: "POST only" });
    // ponytail: no rate limit, same exposure as the old Supabase anon insert.
    // If spam shows up, put a Cloudflare Worker with edge rate limiting in front (see Neon's production-hardening guide).
    if (Number(req.headers.get("content-length")) > MAX_BYTES + 1_000_000)
      return reply(413, { error: "Attachments are too big (max 25 MB in total)." });

    let form;
    try { form = await req.formData(); } catch { return reply(400, { error: "Expected a form upload." }); }
    const message = String(form.get("message") ?? "").trim();
    const page = String(form.get("page") ?? "").slice(0, 200) || null;
    const files = form.getAll("files").filter((f) => f instanceof File && f.size > 0);

    if (!message && !files.length) return reply(400, { error: "Please write something or attach a file." });
    if (message.length > MAX_TEXT) return reply(413, { error: `Review is too long (max ${MAX_TEXT} characters).` });
    if (files.length > MAX_FILES) return reply(413, { error: `Too many files (max ${MAX_FILES}).` });
    if (files.reduce((n, f) => n + f.size, 0) > MAX_BYTES)
      return reply(413, { error: "Attachments are too big (max 25 MB in total)." });

    try {
      const folder = crypto.randomUUID();
      const uploaded = [];
      for (const [i, f] of files.entries()) {
        const key = `${folder}/${i}_${f.name.replace(/[^\w.\-]+/g, "_")}`;
        await s3.send(new PutObjectCommand({
          Bucket: BUCKET, Key: key,
          Body: Buffer.from(await f.arrayBuffer()),
          ContentType: f.type || "application/octet-stream",
        }));
        uploaded.push({ path: key, name: f.name, size: f.size, type: f.type });
      }
      await pool.query(
        "insert into reviews (message, page, files) values ($1, $2, $3)",
        [message, page, JSON.stringify(uploaded)],
      );
      return reply(201, { ok: true });
    } catch (err) {
      console.error("review save failed", err);
      return reply(500, { error: "Couldn't save your review. Please try again." });
    }
  },
};
