import { useEffect, useState } from "react";
import { AppShell, type AppRoute } from "./components/AppShell";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { AgentPage } from "./pages/AgentPage";
import { CapturePage } from "./pages/CapturePage";
import { LoginPage } from "./pages/LoginPage";
import { MemoriesPage } from "./pages/MemoriesPage";
import { TracesPage } from "./pages/TracesPage";
import { WorkspacePage } from "./pages/WorkspacePage";

function normalizeRoute(pathname: string): AppRoute {
  if (
    pathname === "/memories" ||
    pathname === "/workspace" ||
    pathname === "/agents" ||
    pathname === "/traces"
  ) {
    return pathname;
  }
  return "/";
}

function AuthenticatedApp() {
  const { user, isInitializing } = useAuth();
  const [route, setRoute] = useState<AppRoute>(() => normalizeRoute(window.location.pathname));

  useEffect(() => {
    const onPopState = () => setRoute(normalizeRoute(window.location.pathname));
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  function navigate(nextRoute: AppRoute) {
    if (nextRoute !== route) {
      window.history.pushState({}, "", nextRoute);
      setRoute(nextRoute);
    }
  }

  if (isInitializing) {
    return (
      <div
        style={{
          minHeight: "100vh",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "var(--text-muted)",
        }}
      >
        Initializing Neo AI...
      </div>
    );
  }

  if (!user) {
    return <LoginPage />;
  }

  const page =
    route === "/memories" ? <MemoriesPage />
    : route === "/workspace" ? <WorkspacePage />
    : route === "/agents" ? <AgentPage />
    : route === "/traces" ? <TracesPage />
    : <CapturePage />;

  return <AppShell currentRoute={route} onNavigate={navigate}>{page}</AppShell>;
}

export function App() {
  return (
    <ErrorBoundary>
      <AuthProvider>
        <AuthenticatedApp />
      </AuthProvider>
    </ErrorBoundary>
  );
}

export default App;
