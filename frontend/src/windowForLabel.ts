export type WindowKind = "overlay" | "main";

/**
 * Pure routing decision used by App.tsx, factored into its own module (not
 * src/lib/*, not src/components/*) so it can be unit tested without a Tauri
 * IPC context and without tripping the react-refresh only-export-components
 * rule on App.tsx: every label other than "overlay" routes to the main
 * window.
 */
export function windowForLabel(label: string): WindowKind {
  return label === "overlay" ? "overlay" : "main";
}
