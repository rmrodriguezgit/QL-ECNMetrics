import { type ReactNode, useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  LoaderCircle,
  MessageCircleQuestion,
  Plus,
  Send,
  Sparkles,
  Trash2,
  Workflow,
  X,
} from 'lucide-react';
import { isCloudAIEnabled } from '../engine/aiStatus';
import { buildGroundedAnswer, retrieveCards } from '../engine/brain';
import { NODE_CATALOG } from '../engine/catalog';
import { BrainAskResponse, NodeKind } from '../engine/types';

type Message =
  | { role: 'user'; text: string }
  | { role: 'assistant'; result: BrainAskResponse }
  | { role: 'error'; text: string };

const STARTERS = [
  '¿Qué es el p-valor?',
  '¿Cómo funciona el VIF?',
  '¿Qué herramienta uso para raíz unitaria?',
  '¿Qué series ofrece FRED?',
];

const KIND_LABEL: Record<'tool' | 'concept' | 'module' | 'example', string> = {
  tool: 'Herramienta',
  concept: 'Concepto',
  module: 'Módulo',
  example: 'Ejemplo',
};

function RichText({ text }: { text: string }) {
  return (
    <div className="space-y-2">
      {text.split(/\n{2,}/).map((para, i) => (
        <p key={i} className="leading-relaxed">
          {para.split(/(\*\*[^*]+\*\*)/).map((part, j): ReactNode =>
            part.startsWith('**') && part.endsWith('**') ? (
              <strong key={j} className="font-semibold text-[#f1f5f9]">
                {part.slice(2, -2)}
              </strong>
            ) : (
              part
            )
          )}
        </p>
      ))}
    </div>
  );
}

interface BrainAssistantProps {
  selectedType?: NodeKind;
  onAddTool: (kind: NodeKind) => void;
  onOpenExample: (id: string) => void;
  onSendToBuilder: (prompt: string) => void;
}

export function BrainAssistant({
  selectedType,
  onAddTool,
  onOpenExample,
  onSendToBuilder,
}: BrainAssistantProps) {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState('');
  const [pending, setPending] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages, pending, open]);

  const ask = async (rawQuestion: string) => {
    const question = rawQuestion.trim();
    if (!question || pending) return;
    setDraft('');
    setMessages((prev) => [...prev, { role: 'user', text: question }]);
    setPending(true);

    try {
      const cards = retrieveCards(question, selectedType, 6);
      const base = buildGroundedAnswer(question, selectedType, null);

      let finalResult: BrainAskResponse = base;
      const cloudEnabled = await isCloudAIEnabled();
      if (cloudEnabled) {
        try {
          const res = await fetch('/api/brain/ask', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, cards }),
          });
          if (res.ok) {
            const data = await res.json();
            if (typeof data.answer === 'string' && data.answer.trim()) {
              finalResult = {
                ...base,
                answer: data.answer,
                engine: 'gemini',
                model: data.model || 'gemini-helium',
                followUp: Array.isArray(data.followUp) && data.followUp.length ? data.followUp : base.followUp,
              };
            }
          }
        } catch {
          // Transparently keep grounded local answer
        }
      }

      setMessages((prev) => [...prev, { role: 'assistant', result: finalResult }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'error', text: err instanceof Error ? err.message : 'Error al procesar la pregunta.' },
      ]);
    } finally {
      setPending(false);
    }
  };

  const suggestions =
    messages.length > 0 && messages[messages.length - 1].role === 'assistant'
      ? (messages[messages.length - 1] as { role: 'assistant'; result: BrainAskResponse }).result.followUp
      : STARTERS;

  return (
    <div className="fixed bottom-9 right-4 z-40 flex flex-col items-end gap-2">
      {open && (
        <section
          aria-label="Cerebro Tutor"
          className="w-[min(390px,calc(100vw-32px))] h-[min(520px,calc(100vh-140px))] rounded-xl border border-[#4a3d66] bg-[#101824] shadow-2xl flex flex-col overflow-hidden"
        >
          <header className="px-4 py-3 border-b border-[#243549] flex items-center justify-between gap-2 shrink-0 bg-[#131b29]">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-7 h-7 rounded-md bg-[#231c33] text-[#c49af8] flex items-center justify-center shrink-0">
                <MessageCircleQuestion className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <h2 className="text-xs font-semibold text-[#e4edf5]">Cerebro Tutor</h2>
                <p className="text-[10px] text-[#98b0c7] truncate">
                  Glosario (135 términos) · catálogo · recorridos
                </p>
              </div>
            </div>
            <div className="flex items-center gap-1 shrink-0">
              {messages.length > 0 && (
                <button
                  type="button"
                  onClick={() => setMessages([])}
                  aria-label="Limpiar conversación"
                  className="p-1.5 rounded text-[#98b0c7] hover:text-white hover:bg-[#1e2d42]"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="Cerrar Cerebro Tutor"
                className="p-1.5 rounded text-[#98b0c7] hover:text-white hover:bg-[#1e2d42]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </header>

          <div ref={listRef} className="flex-1 overflow-y-auto p-3.5 space-y-3 text-xs">
            {messages.length === 0 && (
              <div className="py-6 text-center space-y-2 text-[#98b0c7]">
                <Sparkles className="w-5 h-5 text-[#c49af8] mx-auto" />
                <p className="leading-relaxed">
                  Pregunta qué significa un concepto, qué hace una herramienta o qué recorrido abrir.
                  {selectedType && NODE_CATALOG[selectedType] ? ` «Este nodo» se refiere a ${NODE_CATALOG[selectedType].label}.` : ''}
                </p>
              </div>
            )}

            {messages.map((msg, i) =>
              msg.role === 'user' ? (
                <div
                  key={i}
                  className="ml-8 rounded-lg bg-[#231c33] border border-[#4a3d66] px-3 py-2 text-[#f1eaff]"
                >
                  {msg.text}
                </div>
              ) : msg.role === 'error' ? (
                <div
                  key={i}
                  className="mr-6 rounded-lg bg-[#261418] border border-[#6e2f36] px-3 py-2 text-[#fca5a5]"
                >
                  {msg.text}
                </div>
              ) : (
                <div
                  key={i}
                  className="mr-4 rounded-lg bg-[#141f2e] border border-[#243549] p-3 text-[#cbd5e1] space-y-2.5"
                >
                  <RichText text={msg.result.answer} />
                  {msg.result.sources.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-1">
                      {msg.result.sources.slice(0, 4).map((src) => (
                        <span
                          key={src.id}
                          className="text-[10px] px-1.5 py-0.5 rounded bg-[#0d141e] border border-[#26384d] text-[#98b0c7]"
                        >
                          {KIND_LABEL[src.kind]} · {src.title}
                        </span>
                      ))}
                    </div>
                  )}
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {msg.result.actions.map((action) =>
                      action.type === 'add_tool' ? (
                        <button
                          key={action.kind}
                          type="button"
                          onClick={() => onAddTool(action.kind)}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[#315347] bg-[#172c27] text-[10px] text-[#a5dfcc] hover:border-[#6cc9ac]"
                        >
                          <Plus className="w-3 h-3" /> Añadir {action.label}
                        </button>
                      ) : (
                        <button
                          key={action.id}
                          type="button"
                          onClick={() => onOpenExample(action.id)}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[#354c66] bg-[#172334] text-[10px] text-[#c9dfed] hover:border-[#60a5fa]"
                        >
                          <BookOpen className="w-3 h-3" /> Abrir {action.label}
                        </button>
                      )
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        setOpen(false);
                        onSendToBuilder(msg.result.question);
                      }}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[#5b4b7a] bg-[#231c33] text-[10px] text-[#d6c4f5] hover:border-[#c49af8]"
                    >
                      <Workflow className="w-3 h-3" /> Pasar al Constructor
                    </button>
                  </div>
                  <div className="text-[10px] text-[#6e88a1]">
                    {msg.result.engine === 'gemini'
                      ? `Redactado por ${msg.result.model || 'Gemini IA'} con las fichas citadas`
                      : 'Compuesto desde las fichas del glosario y catálogo local'}
                  </div>
                </div>
              )
            )}

            {pending && (
              <div className="flex items-center gap-2 text-[#98b0c7] px-2">
                <LoaderCircle className="w-3.5 h-3.5 animate-spin text-[#c49af8]" />
                <span>Buscando en las fichas...</span>
              </div>
            )}
          </div>

          <div className="px-3 py-2 border-t border-[#1c2b3d] flex flex-wrap gap-1.5 bg-[#0e1621]">
            {suggestions.slice(0, 3).map((s) => (
              <button
                key={s}
                type="button"
                disabled={pending}
                onClick={() => void ask(s)}
                className="text-[10px] px-2 py-1 rounded border border-[#2b3f57] bg-[#141f2e] text-[#b8cce1] hover:border-[#c49af8] truncate max-w-full"
              >
                {s}
              </button>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void ask(draft);
            }}
            className="p-2.5 border-t border-[#243549] flex items-center gap-2 bg-[#101824]"
          >
            <input
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder="Pregunta sobre econometría..."
              aria-label="Pregunta para el Cerebro Tutor"
              className="flex-1 px-3 py-1.5 rounded-md border border-[#33435a] bg-[#0b121b] text-xs text-[#e4edf5] focus:border-[#c49af8] focus:outline-none"
            />
            <button
              type="submit"
              disabled={!draft.trim() || pending}
              aria-label="Enviar pregunta"
              className="p-2 rounded-md bg-[#c49af8] text-[#160f24] hover:bg-[#d2affb] disabled:opacity-45"
            >
              <Send className="w-3.5 h-3.5" />
            </button>
          </form>
        </section>
      )}

      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label={open ? 'Cerrar Cerebro Tutor' : 'Abrir Cerebro Tutor'}
        className="inline-flex items-center gap-2.5 pl-2.5 pr-3.5 py-2 rounded-full border border-[#5b4b7a] bg-[#171324]/95 text-[#e4edf5] shadow-xl hover:border-[#c49af8] transition-colors backdrop-blur-sm"
      >
        <span className="w-7 h-7 rounded-full bg-[#2a2040] text-[#c49af8] flex items-center justify-center">
          <MessageCircleQuestion className="w-4 h-4" />
        </span>
        <span className="text-left leading-tight">
          <span className="block text-xs font-semibold">Cerebro Tutor</span>
          <span className="block text-[10px] text-[#a797c7]">
            {pending ? 'Respondiendo…' : 'Resuelve dudas'}
          </span>
        </span>
      </button>
    </div>
  );
}
