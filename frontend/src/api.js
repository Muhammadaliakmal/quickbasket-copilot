const API_BASE = (import.meta.env.VITE_API_URL || '').trim().replace(/\/+$/, '')

async function request(path, options = {}, getToken = null) {
  let token = null
  if (getToken) {
    try {
      token = await getToken()
    } catch {
      throw new Error('Could not check your sign-in session. Please sign in again.')
    }
  }

  let response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...(options.headers || {}),
      },
    })
  } catch {
    const hint = import.meta.env.DEV
      ? 'Make sure the backend is running on port 8000.'
      : 'Check the API URL and allowed frontend origin in the deployment settings.'
    throw new Error(`Could not reach the copilot server. ${hint}`)
  }

  let data = null
  try {
    data = await response.json()
  } catch {
    data = null
  }

  if (!response.ok) {
    const detail = data?.detail
    let message = 'Something went wrong. Please try again.'
    if (typeof detail === 'string') {
      message = detail
    } else if (Array.isArray(detail)) {
      message = detail.map((item) => item.msg).filter(Boolean).join(' ') || message
    }
    throw new Error(message)
  }
  if (data === null) {
    throw new Error('The copilot server returned an unexpected response. Check the API URL.')
  }
  return data
}

export function sendMessage(threadId, message, getToken = null) {
  return request(
    '/api/chat',
    {
      method: 'POST',
      body: JSON.stringify({ message, thread_id: threadId || null }),
    },
    getToken,
  )
}

export function sendDecisions(threadId, decisions, getToken = null) {
  return request(
    `/api/chat/${encodeURIComponent(threadId)}/approval`,
    {
      method: 'POST',
      body: JSON.stringify({ decisions }),
    },
    getToken,
  )
}

export function fetchLogSummary(getToken = null) {
  return request('/api/logs/summary', {}, getToken)
}

export function fetchRecentLogs(last = 20, getToken = null) {
  return request(`/api/logs/recent?last=${last}`, {}, getToken)
}

export function fetchStaffOverview(getToken = null) {
  return request('/api/staff/overview', {}, getToken)
}
