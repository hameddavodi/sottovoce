import { getCurrentWindow } from "@tauri-apps/api/window";
import Overlay from "./windows/Overlay";
import Main from "./windows/Main";
import { windowForLabel } from "./windowForLabel";

export default function App() {
  const label = getCurrentWindow().label;
  return windowForLabel(label) === "overlay" ? <Overlay /> : <Main />;
}
