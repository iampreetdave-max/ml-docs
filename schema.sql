-- Neon schema for the review widget. Only the `reviews` Function talks to the database;
-- browsers never connect to it, so no RLS or public roles are needed.
create table if not exists reviews (
  id          uuid primary key default gen_random_uuid(),
  created_at  timestamptz not null default now(),
  message     text not null default '',
  page        text,
  files       jsonb not null default '[]'::jsonb   -- keys of uploaded files in the review-files bucket
);
