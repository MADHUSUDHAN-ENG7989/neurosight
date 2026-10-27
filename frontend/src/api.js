// Empty in production so nginx can reverse-proxy /api and /uploads.
// Vite's dev server proxies the same paths to the local backend.
export const API = import.meta.env.VITE_API_URL ?? '';
