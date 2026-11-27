import { useEffect, useState } from "react";

export type Scheme = "light" | "dark";

const query = "(prefers-color-scheme: dark)";

/** The OS colour scheme, kept current, for the parts styled outside CSS (map paint). */
export function useColorScheme(): Scheme {
  const [scheme, setScheme] = useState<Scheme>(() => (window.matchMedia(query).matches ? "dark" : "light"));
  useEffect(() => {
    const media = window.matchMedia(query);
    const onChange = () => setScheme(media.matches ? "dark" : "light");
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);
  return scheme;
}

/** A theme token's current value (theme.css). */
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
