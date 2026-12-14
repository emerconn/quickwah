import type {
  CactInspectorResponse,
  CaptureToggleResponse,
  PipelineTurnRecord,
  SandboxAgentRequest,
  SandboxPipelineRequest,
  SandboxSttRequest,
  SandboxTtsRequest,
  SandboxTurnResponse,
  SttPartialEvent,
  UiStateResponse,
  UiTurnsResponse,
} from './types';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`${res.status} ${res.statusText}${body ? `: ${body.slice(0, 200)}` : ''}`);
  }
  return (await res.json()) as T;
}

export function fetchUiState(): Promise<UiStateResponse> {
  return jsonFetch<UiStateResponse>('/api/ui/state');
}

export function fetchCactInspection(): Promise<CactInspectorResponse> {
  return jsonFetch<CactInspectorResponse>('/api/ui/cact');
}

export function fetchTurns(): Promise<UiTurnsResponse> {
  return jsonFetch<UiTurnsResponse>('/api/ui/turns');
}

export function clearTurns(): Promise<UiTurnsResponse> {
  return jsonFetch<UiTurnsResponse>('/api/ui/turns', {
    method: 'DELETE',
  });
}

export function setCaptureEnabled(enabled: boolean): Promise<CaptureToggleResponse> {
  return jsonFetch<CaptureToggleResponse>('/api/ui/capture', {
    method: 'POST',
    body: JSON.stringify({ enabled }),
  });
}

export function runSandboxStt(req: SandboxSttRequest): Promise<SandboxTurnResponse> {
  return jsonFetch<SandboxTurnResponse>('/api/ui/sandbox/stt', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function runSandboxAgent(req: SandboxAgentRequest): Promise<SandboxTurnResponse> {
  return jsonFetch<SandboxTurnResponse>('/api/ui/sandbox/agent', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function runSandboxTts(req: SandboxTtsRequest): Promise<SandboxTurnResponse> {
  return jsonFetch<SandboxTurnResponse>('/api/ui/sandbox/tts', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function runSandboxPipeline(req: SandboxPipelineRequest): Promise<SandboxTurnResponse> {
  return jsonFetch<SandboxTurnResponse>('/api/ui/sandbox/pipeline', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export interface SseHandlers {
  onStatus: (status: 'connecting' | 'live' | 'reconnecting') => void;
  onState: (state: UiStateResponse) => void;
  onTurn: (turn: PipelineTurnRecord) => void;
  onTurnsCleared: () => void;
  onPartial: (partial: SttPartialEvent) => void;
}

export function subscribeUiEvents(handlers: SseHandlers): () => void {
  let closed = false;
  let es: EventSource | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;

  const connect = () => {
    if (closed) return;
    handlers.onStatus('connecting');
    es = new EventSource('/api/ui/events');

    es.onopen = () => {
      handlers.onStatus('live');
    };

    es.addEventListener('state', (ev) => {
      try {
        handlers.onState(JSON.parse((ev as MessageEvent).data) as UiStateResponse);
      } catch {
        // ignore malformed event
      }
    });

    es.addEventListener('turn', (ev) => {
      try {
        handlers.onTurn(JSON.parse((ev as MessageEvent).data) as PipelineTurnRecord);
      } catch {
        // ignore malformed event
      }
    });

    es.addEventListener('turns_cleared', () => {
      handlers.onTurnsCleared();
    });

    es.addEventListener('stt_partial', (ev) => {
      try {
        handlers.onPartial(JSON.parse((ev as MessageEvent).data) as SttPartialEvent);
      } catch {
        // ignore malformed event
      }
    });

    es.onerror = () => {
      es?.close();
      es = null;
      if (!closed) {
        handlers.onStatus('reconnecting');
        retryTimer = setTimeout(connect, 2500);
      }
    };
  };

  connect();

  return () => {
    closed = true;
    if (retryTimer) clearTimeout(retryTimer);
    es?.close();
  };
}
