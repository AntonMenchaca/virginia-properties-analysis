import type { ReactNode } from "react";

export function Panel({ empty, children }: { empty: string; children?: ReactNode }) {
  return (
    <aside className="panel" aria-label="Details">
      {children ?? <p className="empty">{empty}</p>}
    </aside>
  );
}
