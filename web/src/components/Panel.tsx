import type { ReactNode } from "react";

export function Panel({ children }: { children?: ReactNode }) {
  return (
    <aside className="panel" aria-label="Details">
      {children ?? <p className="empty">Click a county to see its details.</p>}
    </aside>
  );
}
