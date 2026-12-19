// Thin wrapper around the FastAPI backend.
async function req(path, opts = {}) {
  const res = await fetch(path, opts)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const j = await res.json()
      msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch { /* not JSON */ }
    throw new Error(msg)
  }
  return res.json()
}

const json = (body) => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const api = {
  health: () => req('/api/health'),
  // falls back to the metrics bundled at build time when the API is not running
  metrics: () => req('/api/model-metrics').catch(() => req('./metrics.json')),
  stats: () => req('/api/stats'),
  exams: () => req('/api/exams'),
  createExam: (exam) => req('/api/exams', json(exam)),
  fetchReference: (question, source) => req('/api/references/fetch', json({ question, source })),
  scoreText: (body) => req('/api/score-text', json(body)),
  evaluations: () => req('/api/evaluations'),
  evaluation: (id) => req(`/api/evaluations/${id}`),
  setMode: (id, mode) => req(`/api/evaluations/${id}/mode/${mode}`, { method: 'POST' }),
  remove: (id) => req(`/api/evaluations/${id}`, { method: 'DELETE' }),
  demo: (mode) => req(`/api/demo?mode=${mode}`, { method: 'POST' }),
  evaluate: (form) => req('/api/evaluations', { method: 'POST', body: form }),
  reportUrl: (id) => `/api/evaluations/${id}/report`,
  pageUrl: (id, n) => `/api/evaluations/${id}/pages/${n}`,
}

export const SAMPLE_EXAM = {
  title: 'Machine Learning – Internal Assessment II',
  subject: 'Machine Learning',
  questions: [
    { number: 1, max_marks: 5, reference_source: 'teacher', question: 'What is overfitting and how can it be reduced?',
      reference_answer: 'Overfitting occurs when a model learns the training data too well, including its noise, so it performs well on training data but poorly on unseen test data. It can be reduced by regularization, dropout, early stopping, cross validation or using more training data.' },
    { number: 2, max_marks: 5, reference_source: 'teacher', question: 'Explain the backpropagation algorithm.',
      reference_answer: 'Backpropagation trains a neural network by computing the gradient of the loss function with respect to every weight using the chain rule. The error is propagated backward from the output layer to the input layer and the weights are updated with gradient descent.' },
    { number: 3, max_marks: 5, reference_source: 'teacher', question: 'Differentiate between supervised and unsupervised learning.',
      reference_answer: 'Supervised learning trains a model on labelled data where each input has a known output, for example classification and regression. Unsupervised learning uses unlabelled data and finds hidden patterns or structure, for example clustering and dimensionality reduction.' },
    { number: 4, max_marks: 5, reference_source: 'teacher', question: 'What is the role of an activation function in a neural network?',
      reference_answer: 'An activation function introduces non linearity into the network so that it can learn complex patterns. Without it the network would behave like a linear model. Common activation functions are ReLU, sigmoid and tanh.' },
  ],
}
