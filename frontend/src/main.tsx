import "@fontsource-variable/archivo/wdth.css";
import { createRoot } from "react-dom/client";
import { DEMO } from "./api";
import { App } from "./App";
import { Showroom } from "./Showroom";
import "./styles.css";

createRoot(document.getElementById("root")!).render(DEMO ? <Showroom /> : <App />);
