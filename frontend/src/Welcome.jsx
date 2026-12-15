import React from 'react'
import './chat.css'

// One card per agent tool (agent/tools.py TOOL_DISPATCH). The wording drives the planner's tool choice, so re-check routing if you edit it.
const EXAMPLES = [
  { tag: 'Semantic search', q: "What makes LLMs hallucinate, and which fixes actually work?" }, // rag_retrieval
  { tag: 'SQL analytics', q: "Which research categories dominated 2024, by paper count?" }, // sql_analytics
  { tag: 'Co-author graph', q: "Who does Sergey Levine co-author with most often?" }, // graph_query
  { tag: 'Live arXiv', q: "What are the newest arXiv papers on speculative decoding?" }, // arxiv_search
  { tag: 'Web search', q: "Which AI models were released this week, according to the web?" }, // web_search
]

export default function Welcome({ onPick, greetingName }) {
  return (
    <div className="welcome">
      <h1 className="welcome-title">{greetingName ? `Welcome back, ${greetingName}` : 'What would you like to research?'}</h1>
      <p className="welcome-scope">80k+ arXiv AI and ML papers, 2016 to today, updated nightly. Plus live arXiv and web search.</p>
      <div className="welcome-grid">
        {EXAMPLES.map(({ tag, q }) => (
          <button key={q} className="welcome-card" onClick={() => onPick(q)}>
            <span className="welcome-tag">{tag}</span>
            <span className="welcome-q">{q}</span>
          </button>
        ))}
      </div>
    </div>
  )
}
