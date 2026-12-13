const API_BASE = import.meta.env.VITE_API_BASE ?? '';

async function request(path, options) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body && body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(detail);
  }
  return res.json();
}

export function fetchWorkspace(datasetId) {
  return request(`/api/workspace/${datasetId}`);
}

export function fetchPrediction(datasetId, mode, values) {
  return request(`/api/predict/${datasetId}/${mode}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ values }),
  });
}
