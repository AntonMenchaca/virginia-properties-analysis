/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Where the web data lives; defaults to /data (public/data). */
  readonly VITE_DATA_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
