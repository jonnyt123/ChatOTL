'use client';

import { loadSavedFiles } from '@/lib/files/saved-file-load';
import { filterConversationHistory, groupConversationHistory } from '@/lib/chat/conversation-history';
import { composerLengthState } from '@/lib/chat/composer-limits';
import { conversationDraftKey, readConversationDraft, writeConversationDraft, moveConversationDraft, rekeyConversationDrafts, type ConversationDrafts } from '@/lib/chat/conversation-drafts';
import { normalizeConversationTitle, readRevisionDocumentIds, MAX_CONVERSATION_TITLE, MAX_REVISION_TEXT, type RevisionMode } from '@/lib/chat/conversation-management';

import { ChangeEvent, FormEvent, useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import NextImage from 'next/image';
import Link from 'next/link';
import { Brand } from '../site-chrome';
import ReplyContent from './reply-content';
import IdeaDirectionButtons from '../idea-direction-buttons';
import dynamic from 'next/dynamic';
import { useRouter } from 'next/navigation';
import {
  ArrowLeft,
  ArrowDown,
  ArrowUp,
  BookOpen,
  Calculator,
  Check,
  Copy,
  CreditCard,
  Download,
  FileText,
  Folder,
  GitBranch,
  Globe,
  ImageIcon,
  Layers3,
  Loader2,
  MessageSquare,
  Menu,
  Pencil,
  RefreshCw,
  Plug,
  Plus,
  Search,
  Settings,
  Square,
  Trash2,
  Users,
  X,
} from 'lucide-react';
import { createClient } from '@/lib/supabase/client';
import { CHAT_MODEL_OPTIONS, DEEPSEEK_CHAT_MODEL, OTL_NANO53_PREVIEW_MODEL, OTL_NANO53_PREVIEW_WARNING, chatModelLabel } from '@/lib/ai/models';
import { chatErrorText, isUpgradeRequired } from '@/lib/chat/error-policy';
import { ideaDirectionsFromMetadata } from '@/lib/chat/idea-directions';
import { readChatReply, ChatReplyDebugError } from '@/lib/chat/reply-stream';
import { readChatPreferences } from '@/lib/chat/preferences';
import { cancelSpeech, speakReply, unlockSpeechSynthesis } from '@/lib/chat/speech';
import { emitDebugEvent } from '@/lib/debug/events';
import { safeRequestRef } from '@/lib/debug/diagnostics';
import { isReferencePlugin, readReferenceLookup, referencePluginFromMetadata, REFERENCE_PLUGINS, type ReferencePluginId } from '@/lib/chat/reference-plugins';
import { webSourcesFromMetadata } from '@/lib/chat/web-sources';
import { makeUploadPath, parseUploadRegistration, validateUploadFile, type UploadRegistration } from '@/lib/files/upload-contract';
import { canDiscardUpload, isReadyDocument } from '@/lib/files/registration-lifecycle';
import { isProjectId, type ProjectWorkspace } from '@/lib/workspaces/project';
import { launchTwoAiWorkspace, WorkspaceLaunchError } from '@/lib/workspaces/launch-client';

const TwoAiProjects = dynamic(() => import('./two-ai-projects'), { ssr: false });
const desktopSidebarQuery = '(min-width: 48rem)';
function subscribeToDesktopSidebar(notify: () => void) {
  const media = window.matchMedia(desktopSidebarQuery);
  media.addEventListener('change', notify);
  return () => media.removeEventListener('change', notify);
}
function desktopSidebarVisible() {
  return window.matchMedia(desktopSidebarQuery).matches;
}
function serverSidebarVisible() { return false; }

type Conversation = {
  id: string;
  title: string;
  model: string;
  updated_at: string;
};

type Message = {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
  model?: string | null;
  image_url?: string | null;
  metadata?: unknown;
};

type ChatReplyOptions = {
  model: string;
  documentIds?: string[];
  webSearch?: boolean;
  workspaceId?: string;
  ideaDirectionMessageId?: string;
  referencePlugin?: { id: ReferencePluginId; input: string };
};

type ChatReplyRequest = {
  replyId: string;
  conversationId: string;
  history: Message[];
  options: ChatReplyOptions;
};

type DocumentItem = {
  id: string;
  name: string;
  mime_type: string;
  size_bytes: number;
  status: string;
  created_at: string;
};

type GeneratedImage = {
  assistant_message_id?: string | null;
  url?: string | null;
};

type ComposerMode = 'chat' | 'image' | 'web' | 'team' | ReferencePluginId;
const REFERENCE_PLUGIN_ICONS = { wikipedia: BookOpen, github: GitBranch, currency: Calculator } as const;
type ProjectChat = { workspace: ProjectWorkspace | null; webSearchAvailable: boolean };

async function projectChat(conversationId: string): Promise<ProjectChat | null> {
  try {
    const response = await fetch('/api/workspaces?conversation=' + encodeURIComponent(conversationId), { cache: 'no-store' });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

function formatFileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function deriveTitle(content: string) {
  const compact = content.replace(/\s+/g, ' ').trim();
  if (!compact) return 'New chat';
  return compact.length > 52 ? `${compact.slice(0, 49)}…` : compact;
}

function previousIdeaSource(messages: Message[]) {
  for (const message of messages) {
    if (message.role !== 'user') continue;
    const source = (message.metadata as { idea_source?: { conversationId?: unknown; replyId?: unknown } } | null)?.idea_source;
    if (isProjectId(source?.conversationId) && isProjectId(source?.replyId)) {
      return { conversationId: source.conversationId, replyId: source.replyId };
    }
  }
  return null;
}

export default function ChatPage() {
  const router = useRouter();
  const supabase = useMemo(() => createClient(), []);
  const historyRequestRef = useRef(0);
  const submitInProgress = useRef(false);
  const teamLaunchRef = useRef<{ goal: string; id: string } | null>(null);
  const replyController = useRef<AbortController | null>(null);
  const pluginDialogRef = useRef<HTMLDialogElement | null>(null);
  const savedFilesDialogRef = useRef<HTMLDialogElement | null>(null);
  const savedFilesTriggerRef = useRef<HTMLButtonElement | null>(null);
  const savedFileSearchRef = useRef<HTMLInputElement | null>(null);
  const [savedFileSearch, setSavedFileSearch] = useState('');
  const [savedFilesOpen, setSavedFilesOpen] = useState(false);
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  const transcriptRef = useRef<HTMLDivElement | null>(null);
  const followLatest = useRef(true);
  const [awayFromLatest, setAwayFromLatest] = useState(false);
  const workspaceRef = useRef<HTMLElement | null>(null);
  const sidebarRef = useRef<HTMLElement | null>(null);
  const menuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const menuCloseRef = useRef<HTMLButtonElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const referenceInputRef = useRef<HTMLInputElement | null>(null);
  const [userId, setUserId] = useState<string | null>(null);
  const [autoReadResponses, setAutoReadResponses] = useState(false);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [selectedConversationId, setSelectedConversationId] = useState<string | null>(null);
  const [draftModel, setDraftModel] = useState<string>(DEEPSEEK_CHAT_MODEL);
  const [modelUpdating, setModelUpdating] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [focusedReplyId, setFocusedReplyId] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [filesLoading, setFilesLoading] = useState(true);
  const [filesLoadError, setFilesLoadError] = useState(false);
  const [filesAttempt, setFilesAttempt] = useState(0);
  const [attachedDocumentIds, setAttachedDocumentIds] = useState<string[]>([]);
  // Drafts remain ephemeral in memory. Keep their namespace stable while auth hydrates.
  const [drafts, setDrafts] = useState<ConversationDrafts>({});
  const [draftOwnerId, setDraftOwnerId] = useState<string | null>(null);
  // Re-key once during the render that observes the resolved auth owner. This
  // avoids an effect-driven render that could briefly hide a just-typed draft.
  if (userId && userId !== draftOwnerId) {
    setDrafts(current => draftOwnerId
      ? {}
      : rekeyConversationDrafts(current, null, userId));
    setDraftOwnerId(userId);
  }
  const draftKey = conversationDraftKey(draftOwnerId, selectedConversationId);
  const input = readConversationDraft(drafts, draftKey);
  function setInput(value: string) {
    setDrafts(current => writeConversationDraft(current, draftKey, value));
  }
  const [search, setSearch] = useState('');
  const historySearchRef = useRef<HTMLInputElement | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const desktopSidebarOpen = useSyncExternalStore(subscribeToDesktopSidebar, desktopSidebarVisible, serverSidebarVisible);
  const [composerMode, setComposerMode] = useState<ComposerMode>('chat');
  const [referenceInput, setReferenceInput] = useState('');
  const reference = isReferencePlugin(composerMode) ? REFERENCE_PLUGINS[composerMode] : null;
  const [plugins, setPlugins] = useState({
    webSearch: false, imageGeneration: false, workspaces: false, collaborativeRuns: false,
    referencePlugins: [] as ReferencePluginId[],
  });
  const [activeWorkspace, setActiveWorkspace] = useState<ProjectWorkspace | null>(null);
  const [fusionMode, setFusionMode] = useState(false);
  const [fusionIds, setFusionIds] = useState<string[]>([]);
  const [fusionBusy, setFusionBusy] = useState(false);
  const [uploadingFile, setUploadingFile] = useState(false);
  const registrationBusy = useRef(false);
  const [pendingRegistration, setPendingRegistration] = useState<UploadRegistration | null>(null);
  const [deletingDocumentId, setDeletingDocumentId] = useState<string | null>(null);
  const [pendingMode, setPendingMode] = useState<ComposerMode | null>(null);
  const isLoading = pendingMode !== null;
  const composerLength = composerLengthState(input, composerMode);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [failedReply, setFailedReply] = useState<ChatReplyRequest | null>(null);
  const [canStopReply, setCanStopReply] = useState(false);
  const [replyStopped, setReplyStopped] = useState(false);
  const [upgradeRequired, setUpgradeRequired] = useState(false);
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const [chatActionStatus, setChatActionStatus] = useState('');
  const renameDialog = useRef<HTMLDialogElement | null>(null);
  const renameBusyRef = useRef(false);
  const [renameBusy, setRenameBusy] = useState(false);
  const [renameTarget, setRenameTarget] = useState<Conversation | null>(null);
  const [renameTitle, setRenameTitle] = useState('');
  const [renameError, setRenameError] = useState('');
  const revisionDialog = useRef<HTMLDialogElement | null>(null);
  const [revisionTarget, setRevisionTarget] = useState<{ message: Message; mode: RevisionMode } | null>(null);
  const [revisionText, setRevisionText] = useState('');
  const [revisionFiles, setRevisionFiles] = useState<string[]>([]);

  useEffect(() => () => cancelSpeech(), []);

  useEffect(() => {
    if (!autoReadResponses || !('speechSynthesis' in window)) return;
    let unlocked = false;
    const unlock = () => {
      if (unlocked) return;
      unlocked = true;
      unlockSpeechSynthesis();
      document.removeEventListener('touchstart', unlock);
      document.removeEventListener('click', unlock);
      document.removeEventListener('keydown', unlock);
    };
    document.addEventListener('touchstart', unlock, { once: true, passive: true });
    document.addEventListener('click', unlock, { once: true });
    document.addEventListener('keydown', unlock, { once: true });
    return () => {
      document.removeEventListener('touchstart', unlock);
      document.removeEventListener('click', unlock);
      document.removeEventListener('keydown', unlock);
    };
  }, [autoReadResponses]);

  const filteredConversations = useMemo(() => filterConversationHistory(conversations, search), [conversations, search]);
  const historyGroups = useMemo(() => groupConversationHistory(filteredConversations), [filteredConversations]);

  const recoverableUpload = pendingRegistration && userId && parseUploadRegistration(pendingRegistration, userId).value &&
    !documents.some(document => document.id === pendingRegistration.id && isReadyDocument(document)) ? pendingRegistration : null;
  const activeConversation = conversations.find((conversation) => conversation.id === selectedConversationId) ?? null;
  const selectedModel = activeConversation?.model ?? draftModel;

  async function changeChatModel(nextModel: string) {
    if (!CHAT_MODEL_OPTIONS.some((option) => option.value === nextModel) ||
        isLoading || historyLoading || fusionBusy || modelUpdating) return;
    setError(null);
    if (!activeConversation) {
      setDraftModel(nextModel);
      return;
    }
    if (!userId || activeConversation.model === nextModel) return;
    const conversationId = activeConversation.id;
    setModelUpdating(true);
    try {
      const { data: updatedConversation, error: updateError } = await supabase.from('conversations')
        .update({ model: nextModel })
        .eq('id', conversationId)
        .eq('user_id', userId)
        .select('id,model')
        .maybeSingle();
      if (updateError || updatedConversation?.id !== conversationId || updatedConversation.model !== nextModel) {
        setError('Could not confirm the model change for this conversation. Please try again.');
        return;
      }
      setConversations((current) => current.map((conversation) =>
        conversation.id === conversationId ? { ...conversation, model: nextModel } : conversation
      ));
    } catch {
      setError('Could not confirm the model change for this conversation. Please try again.');
    } finally {
      setModelUpdating(false);
    }
  }

  const previousIdea = useMemo(() => previousIdeaSource(messages), [messages]);
  const attachedDocuments = useMemo(() => documents.filter((document) => isReadyDocument(document) && attachedDocumentIds.includes(document.id)), [documents, attachedDocumentIds]);
  const visibleSavedFiles = useMemo(() => documents.filter(document => document.name.toLowerCase().includes(savedFileSearch.trim().toLowerCase())), [documents, savedFileSearch]);
  const replyToRetry = failedReply && failedReply.conversationId === selectedConversationId &&
    failedReply.history.at(-1)?.id === messages.at(-1)?.id ? failedReply : null;

  useEffect(() => {
    const controller = new AbortController();
    void fetch('/api/plugins', { signal: controller.signal, cache: 'no-store' }).then(async (response) => {
      if (!response.ok) return;
      const data = await response.json() as Partial<typeof plugins>;
      if (!controller.signal.aborted) {
        setPlugins({
          webSearch: data.webSearch === true,
          imageGeneration: data.imageGeneration === true,
          workspaces: data.workspaces === true,
          collaborativeRuns: data.collaborativeRuns === true,
          referencePlugins: Array.isArray(data.referencePlugins) ? data.referencePlugins.filter(isReferencePlugin) : [],
        });
      }
    }).catch(() => undefined);
    return () => controller.abort();
  }, []);

  const mobileDrawerActive = mobileMenuOpen && !desktopSidebarOpen;
  useEffect(() => {
    if (!mobileDrawerActive) return;
    const sidebar = sidebarRef.current;
    const trigger = menuTriggerRef.current;
    menuCloseRef.current?.focus({ preventScroll: true });
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setMobileMenuOpen(false);
      } else if (event.key === 'Tab' && sidebar) {
        const focusable = Array.from(sidebar.querySelectorAll<HTMLElement>('a[href], button:not(:disabled), input:not(:disabled), [tabindex="0"]'))
          .filter(element => element.getClientRects().length > 0 && element.tabIndex >= 0);
        const first = focusable[0];
        const last = focusable.at(-1);
        if (!first || !last) return;
        if (event.shiftKey && (document.activeElement === first || !sidebar.contains(document.activeElement))) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && (document.activeElement === last || !sidebar.contains(document.activeElement))) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
      if (trigger?.getClientRects().length) trigger.focus({ preventScroll: true });
    };
  }, [mobileDrawerActive]);

  // Older WebKit engines do not implement field-sizing: content.
  useEffect(() => {
    const textarea = composerRef.current;
    if (!textarea || window.CSS?.supports('field-sizing', 'content')) return;
    const measure = () => {
      textarea.style.height = 'auto';
      const borderHeight = textarea.offsetHeight - textarea.clientHeight;
      textarea.style.height = Math.ceil(textarea.scrollHeight + borderHeight) + 'px';
    };
    measure();
    const viewport = window.visualViewport;
    window.addEventListener('resize', measure);
    viewport?.addEventListener('resize', measure);
    return () => {
      window.removeEventListener('resize', measure);
      viewport?.removeEventListener('resize', measure);
      textarea.style.removeProperty('height');
    };
  }, [input, composerMode]);

  // Mobile browsers may resize only the visual viewport when the keyboard opens.
  useEffect(() => {
    const workspace = workspaceRef.current;
    const viewport = window.visualViewport;
    if (!workspace || !viewport) return;

    let frame = 0;
    const syncViewport = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (viewport.scale === 1 && viewport.height < window.innerHeight - 80) {
          workspace.style.setProperty('--chat-visible-height', Math.floor(viewport.height) + 'px');
        } else {
          workspace.style.removeProperty('--chat-visible-height');
        }
      });
    };
    syncViewport();
    viewport.addEventListener('resize', syncViewport);
    viewport.addEventListener('scroll', syncViewport);
    window.addEventListener('resize', syncViewport);
    return () => {
      cancelAnimationFrame(frame);
      viewport.removeEventListener('resize', syncViewport);
      viewport.removeEventListener('scroll', syncViewport);
      window.removeEventListener('resize', syncViewport);
      workspace.style.removeProperty('--chat-visible-height');
    };
  }, []);

  useEffect(() => {
    if (isReferencePlugin(composerMode)) referenceInputRef.current?.focus();
  }, [composerMode]);

  function jumpToLatest() {
    followLatest.current = true;
    const transcript = transcriptRef.current;
    if (transcript) {
      transcript.scrollTop = transcript.scrollHeight;
      transcript.focus({ preventScroll: true });
    }
    setAwayFromLatest(false);
  }

  function trackTranscriptScroll() {
    const transcript = transcriptRef.current;
    if (!transcript) return;
    const nearBottom = transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop <= 72;
    followLatest.current = nearBottom;
    setAwayFromLatest(!nearBottom);
  }

  // Follow new content only while the reader is near the end; never pull them
  // away from an older message or explicitly focused idea options.
  useLayoutEffect(() => {
    const transcript = transcriptRef.current;
    if (!historyLoading && followLatest.current && transcript) {
      transcript.scrollTop = transcript.scrollHeight;
    }
  }, [messages, historyLoading, pendingMode]);

  useEffect(() => {
    const transcript = transcriptRef.current;
    const content = transcript?.firstElementChild;
    if (!transcript || !content || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      if (followLatest.current && !historyLoading) transcript.scrollTop = transcript.scrollHeight;
    });
    observer.observe(transcript);
    observer.observe(content);
    return () => observer.disconnect();
  }, [historyLoading, messages.length === 0]);

  useEffect(() => {
    if (!focusedReplyId || historyLoading) return;
    const options = document.getElementById('chat-ideas-' + focusedReplyId);
    options?.focus({ preventScroll: true });
    options?.scrollIntoView({ block: 'start' });
  }, [focusedReplyId, historyLoading]);

  const openInitialProjectChat = useEffectEvent((id: string, settings: ProjectChat) => loadConversation(id, { project: settings }));

  useEffect(() => {
    let cancelled = false;
    const initialHistoryRequest = historyRequestRef.current;

    async function initialize() {
      const { data, error: userError } = await supabase.auth.getUser();
      if (cancelled) return;
      if (userError || !data.user) {
        router.replace('/auth?next=/chat');
        return;
      }

      setUserId(data.user.id);
      try {
        const saved = sessionStorage.getItem('chatotl-registration:' + data.user.id);
        setPendingRegistration(parseUploadRegistration(saved ? JSON.parse(saved) : null, data.user.id).value);
      } catch { setPendingRegistration(null); }
      const [conversationResult, preferencesResult] = await Promise.all([
        supabase
          .from('conversations')
          .select('id,title,model,updated_at')
          .eq('archived', false)
          .order('updated_at', { ascending: false })
          .limit(100),
        readChatPreferences(supabase, data.user.id),
      ]);

      if (cancelled) return;
      setAutoReadResponses(!preferencesResult.error && preferencesResult.data?.auto_read_responses === true);
      if (conversationResult.error) setError(conversationResult.error.message);
      else setConversations((conversationResult.data ?? []) as Conversation[]);

      // A user-selected chat or New chat takes precedence over the startup deep link.
      if (cancelled || historyRequestRef.current !== initialHistoryRequest) return;
      const requested = new URLSearchParams(window.location.search).get('workspaceChat');
      if (isProjectId(requested)) {
        const settings = await projectChat(requested);
        if (cancelled || historyRequestRef.current !== initialHistoryRequest) return;
        if (settings?.workspace) {
          await openInitialProjectChat(requested, settings);
          return;
        }
        setError('Could not open this project chat.');
      }
      setHistoryLoading(false);
    }

    void initialize().catch(() => {
      if (cancelled || historyRequestRef.current !== initialHistoryRequest) return;
      setError('Could not load your workspace. Please reload to try again.');
      setHistoryLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [router, supabase]);

  // Retry only the optional file list; never remount the workspace or reset a draft.
  useEffect(() => {
    if (!userId) return;
    return loadSavedFiles<DocumentItem>({
      onSuccess(documents) {
        setDocuments(documents);
        setFilesLoadError(false);
        setFilesLoading(false);
      },
      onFailure() {
        setFilesLoadError(true);
        setFilesLoading(false);
      },
    });
  }, [userId, filesAttempt]);

  function retryFiles() {
    if (filesLoading || uploadingFile || deletingDocumentId || !userId) return;
    setFilesLoading(true);
    setFilesAttempt(current => current + 1);
  }

  async function refreshConversations() {
    const { data, error: conversationError } = await supabase
      .from('conversations')
      .select('id,title,model,updated_at')
      .eq('archived', false)
      .order('updated_at', { ascending: false })
      .limit(100);

    if (conversationError) {
      setError(conversationError.message);
      return;
    }
    setConversations((data ?? []) as Conversation[]);
  }

  async function loadConversation(conversationId: string, { project, replyId, force }: {
    project?: ProjectChat;
    replyId?: string;
    force?: boolean;
  } = {}) {
    if ((isLoading && !force) || fusionBusy) return;
    cancelSpeech();
    const requestId = ++historyRequestRef.current;
    setHistoryLoading(true);
    setError(null);
    setFailedReply(null);
    setReplyStopped(false);
    setFocusedReplyId(null);
    setMobileMenuOpen(false);

    try {
      const [messageResult, linkedResult, imageMap, projectSettings, origin] = await Promise.all([
        supabase
          .from('messages')
          .select('id,role,content,created_at,model,metadata')
          .eq('conversation_id', conversationId)
          .order('created_at', { ascending: true }),
        supabase
          .from('conversation_documents')
          .select('document_id')
          .eq('conversation_id', conversationId),
        fetch(`/api/images?conversationId=${encodeURIComponent(conversationId)}`, { cache: 'no-store' })
          .then(async (response) => {
            const images = new Map<string, string>();
            if (!response.ok) return images;
            const data = await response.json();
            for (const image of (data.images ?? []) as GeneratedImage[]) {
              if (image.assistant_message_id && image.url) images.set(image.assistant_message_id, image.url);
            }
            return images;
          })
          .catch(() => new Map<string, string>()),
        project ?? (plugins.workspaces ? projectChat(conversationId) : null),
        replyId && userId ? supabase.from('conversations')
          .select('id,title,model,updated_at')
          .eq('id', conversationId)
          .eq('user_id', userId)
          .eq('archived', false)
          .maybeSingle() : null,
      ]);

      if (historyRequestRef.current !== requestId) return;
      if (messageResult.error) throw new Error(messageResult.error.message);
      const visible = (messageResult.data ?? [])
        .filter((message) => message.role === 'user' || message.role === 'assistant')
        .map((message) => ({
          ...(message as Message),
          image_url: imageMap.get(message.id) ?? null,
        }));

      if (replyId) {
        if (origin?.error) throw new Error('Could not load the previous idea options. Please try again.');
        const originReply = visible.find((message) => message.role === 'assistant' && message.id === replyId);
        if (!origin?.data || !originReply || ideaDirectionsFromMetadata(originReply.metadata).length !== 3) {
          setError('The previous idea options are no longer available.');
          return;
        }
        const conversation = origin.data as Conversation;
        setConversations((current) => current.some(({ id }) => id === conversation.id) ? current : [...current, conversation]);
        setFocusedReplyId(replyId);
      }

      const workspace = projectSettings?.workspace ?? null;
      if (workspace || activeWorkspace || isReferencePlugin(composerMode)) {
        setComposerMode(workspace?.web_search_enabled && projectSettings?.webSearchAvailable ? 'web' : 'chat');
      }
      if (linkedResult.error) setError(linkedResult.error.message);
      setAttachedDocumentIds((linkedResult.data ?? []).map((row) => row.document_id as string));
      setSelectedConversationId(conversationId);
      setActiveWorkspace(workspace);
      setReferenceInput('');
      followLatest.current = !replyId;
      setAwayFromLatest(Boolean(replyId));
      setMessages(visible);
    } catch (caught) {
      if (historyRequestRef.current === requestId) {
        setError(caught instanceof Error ? caught.message : 'Could not load this conversation.');
      }
    } finally {
      if (historyRequestRef.current === requestId) setHistoryLoading(false);
    }
  }

  function newChat() {
    if (isLoading || fusionBusy) return;
    cancelSpeech();
    historyRequestRef.current++;
    teamLaunchRef.current = null;
    setHistoryLoading(false);
    setFocusedReplyId(null);
    setSelectedConversationId(null);
    setDraftModel(DEEPSEEK_CHAT_MODEL);
    setActiveWorkspace(null);
    setComposerMode('chat');
    setReferenceInput('');
    setMobileMenuOpen(false);
    followLatest.current = true;
    setAwayFromLatest(false);
    setMessages([]);
    setAttachedDocumentIds([]);
    setError(null);
    setFailedReply(null);
    setReplyStopped(false);
    setUpgradeRequired(false);
  }

  function toggleDocument(documentId: string) {
    setAttachedDocumentIds((current) =>
      current.includes(documentId)
        ? current.filter((id) => id !== documentId)
        : [...current, documentId].slice(-8),
    );
  }

  function rememberRegistration(owner: string, value: UploadRegistration | null) {
    setPendingRegistration(value);
    try {
      if (value) sessionStorage.setItem('chatotl-registration:' + owner, JSON.stringify(value));
      else sessionStorage.removeItem('chatotl-registration:' + owner);
    } catch { /* The in-memory retry remains available if browser storage is unavailable. */ }
  }

  async function recoverRegistration(value: UploadRegistration) {
    if (!userId || registrationBusy.current || uploadingFile || filesLoading || deletingDocumentId) return;
    const parsed = parseUploadRegistration(value, userId);
    if (!parsed.value) { setError(parsed.error); return; }
    registrationBusy.current = true;
    setUploadingFile(true);
    setError(null);
    try {
      const response = await fetch('/api/files', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(parsed.value),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || data?.document?.id !== value.id || !isReadyDocument(data.document)) {
        throw new Error(data?.error ?? 'Could not recover the stored file.');
      }
      const document = data.document as DocumentItem;
      setDocuments(current => [document, ...current.filter(item => item.id !== document.id)]);
      if (pendingRegistration?.id === value.id) rememberRegistration(userId, null);
      setChatActionStatus('File recovered. You can attach it to your chat.');
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not recover the stored file.');
      setFilesLoading(true);
      setFilesAttempt(current => current + 1);
    } finally {
      registrationBusy.current = false;
      setUploadingFile(false);
    }
  }

  async function uploadFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file || registrationBusy.current || uploadingFile || filesLoading) return;
    if (recoverableUpload) { setError('Retry the previous file registration or dismiss its retry details first.'); return; }

    registrationBusy.current = true;
    setUploadingFile(true);
    setError(null);
    let storagePath: string | null = null;
    let registrationStarted = false;

    try {
      if (!userId) throw new Error('Sign in before uploading a file.');
      const validationError = validateUploadFile(file.name, file.size);
      if (validationError) throw new Error(validationError);

      // Upload the binary file directly to private Supabase Storage.
      // Vercel Functions reject request bodies above 4.5 MB, but we allow 15 MB files.
      const id = crypto.randomUUID();
      storagePath = makeUploadPath(userId, id, file.name);
      const { error: uploadError } = await supabase.storage
        .from('chatotl-files')
        .upload(storagePath, file, {
          contentType: file.type || 'application/octet-stream',
          upsert: false,
        });
      if (uploadError) throw uploadError;

      // The application API only receives small, validated metadata and
      // processes the authenticated user's already-stored file.
      const registration = {
        id, name: file.name, sizeBytes: file.size, mimeType: file.type || 'application/octet-stream',
        storagePath, conversationId: selectedConversationId,
      };
      rememberRegistration(userId, registration);
      registrationStarted = true;
      const response = await fetch('/api/files', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(registration),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data?.document || !isReadyDocument(data.document)) {
        throw new Error(data?.error ?? 'Could not process the uploaded file.');
      }

      const document = data.document as DocumentItem;
      storagePath = null;
      rememberRegistration(userId, null);
      setDocuments((current) => [document, ...current.filter((item) => item.id !== document.id)]);
      setAttachedDocumentIds((current) => [...current.filter((documentId) => documentId !== document.id), document.id].slice(-8));
    } catch (caught) {
      if (storagePath && canDiscardUpload(registrationStarted)) {
        await supabase.storage.from('chatotl-files').remove([storagePath]).catch(() => undefined);
      }
      if (registrationStarted) {
        // The server may have committed despite a failed response. Reconcile
        // the list without deleting the object or changing the conversation.
        setFilesLoading(true);
        setFilesAttempt(current => current + 1);
      }
      setError(caught instanceof Error ? caught.message : 'File upload failed.');
    } finally {
      registrationBusy.current = false;
      setUploadingFile(false);
    }
  }

  async function deleteDocument(document: DocumentItem) {
    if (deletingDocumentId || uploadingFile || isLoading || filesLoading) return;
    if (!window.confirm(`Permanently delete "${document.name}" from ChatOTL? It will also be detached from every conversation and this cannot be undone.`)) return;

    setDeletingDocumentId(document.id);
    setError(null);
    try {
      const response = await fetch(`/api/files?id=${encodeURIComponent(document.id)}`, {
        method: 'DELETE',
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data?.ok) {
        throw new Error(data?.error ?? 'Could not delete this file.');
      }
      if (userId && pendingRegistration?.id === document.id) rememberRegistration(userId, null);
      setDocuments((current) => current.filter((item) => item.id !== document.id));
      setAttachedDocumentIds((current) => current.filter((id) => id !== document.id));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not delete this file.');
    } finally {
      setDeletingDocumentId(null);
    }
  }

  function toggleFusionConversation(conversationId: string) {
    setFusionIds((current) =>
      current.includes(conversationId)
        ? current.filter((id) => id !== conversationId)
        : [...current, conversationId].slice(-5),
    );
  }

  async function combineSelected() {
    if (fusionIds.length < 2 || fusionBusy) return;
    setFusionBusy(true);
    setError(null);

    try {
      const response = await fetch('/api/fusion', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sourceConversationIds: fusionIds }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error ?? 'Context Fusion failed.');

      const conversation = data.conversation as Conversation;
      setConversations((current) => [conversation, ...current.filter((item) => item.id !== conversation.id)]);
      setFusionMode(false);
      setFusionIds([]);
      await loadConversation(conversation.id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Context Fusion failed.');
    } finally {
      setFusionBusy(false);
    }
  }

  function openRename() {
    if (!activeConversation || activeWorkspace || isLoading || historyLoading || fusionBusy) return;
    setRenameTarget(activeConversation);
    setRenameTitle(activeConversation.title);
    setRenameError('');
    renameDialog.current?.showModal();
  }

  async function saveConversationName(event: FormEvent) {
    event.preventDefault();
    const title = normalizeConversationTitle(renameTitle);
    const target = renameTarget;
    if (!userId || !target || !title || renameBusyRef.current) return;
    if (title === target.title) { renameDialog.current?.close(); return; }
    renameBusyRef.current = true;
    setRenameBusy(true);
    setRenameError('');
    try {
      const { data, error } = await supabase.from('conversations').update({ title })
        .eq('id', target.id).eq('user_id', userId).eq('archived', false).eq('title', target.title)
        .select('id,title,model,updated_at').maybeSingle();
      if (error || !data || data.id !== target.id || data.title !== title) {
        throw new Error('Could not save the name. If this chat changed elsewhere, reopen it and try again.');
      }
      setConversations(current => current.map(item => item.id === target.id ? data as Conversation : item));
      setChatActionStatus('Conversation renamed.');
      renameDialog.current?.close();
    } catch {
      setRenameError('Could not save the name. If this chat changed elsewhere, reopen it and try again.');
    } finally {
      renameBusyRef.current = false;
      setRenameBusy(false);
    }
  }

  function openRevision(message: Message, mode: RevisionMode) {
    if (!selectedConversationId || activeWorkspace || isLoading || historyLoading || fusionBusy ||
      message.role !== 'user' || !message.content.trim() || message.content.length > MAX_REVISION_TEXT) return;
    setRevisionTarget({ message, mode });
    setRevisionText(message.content);
    setRevisionFiles([]);
    revisionDialog.current?.showModal();
  }

  function submitRevision(event: FormEvent) {
    event.preventDefault();
    const target = revisionTarget;
    if (!target || submitInProgress.current || isLoading || historyLoading || fusionBusy) return;
    const text = revisionText.trim();
    if (target.mode === 'edit' && (!text || text.length > MAX_REVISION_TEXT || text === target.message.content.trim())) return;
    revisionDialog.current?.close();
    void branchFrom(target.message, undefined, { mode: target.mode, ...(target.mode === 'edit' ? { text } : {}), documentIds: revisionFiles });
  }

  async function branchFrom(message: Message, directionIndex?: number, revision?: { mode: RevisionMode; text?: string; documentIds: string[] }) {
    if (!selectedConversationId || submitInProgress.current || isLoading || historyLoading || fusionBusy) return;
    submitInProgress.current = true;
    setPendingMode('chat');
    setError(null);
    setFailedReply(null);
    setReplyStopped(false);
    setUpgradeRequired(false);
    try {
      const response = await fetch('/api/chat/branch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ conversationId: selectedConversationId, messageId: message.id, directionIndex,
          revisionMode: revision?.mode, revisionText: revision?.text, revisionDocumentIds: revision?.documentIds }),
      });
      const result = await response.json().catch(() => null);
      if (!response.ok || !result?.conversation?.id) throw new Error(result?.error ?? 'Could not branch this conversation.');
      const branch = result.conversation as Conversation;
      // Carry the in-progress composer draft into the new branch before
      // selecting it; otherwise the selected conversation's empty draft wins.
      setDrafts(current => moveConversationDraft(current, draftKey, conversationDraftKey(userId, branch.id)));
      setConversations((current) => [branch, ...current]);
      if (directionIndex === undefined && !revision) {
        // The branch action itself sets pendingMode while the request is in
        // flight. Explicitly allow this transition to load the newly created
        // conversation rather than having loadConversation reject its own
        // branch navigation as another busy operation.
        await loadConversation(branch.id, { force: true });
        setMobileMenuOpen(false);
        composerRef.current?.focus();
        return;
      }

      if (!Array.isArray(result.messages) || result.messages.at(-1)?.role !== 'user') {
        throw new Error('Could not load the selected direction. Open its new chat to continue.');
      }
      const continued = result.messages as Message[];
      const retainedIds = revision ? readRevisionDocumentIds(result.documentIds) : [];
      if (!retainedIds || (revision && (retainedIds.length !== revision.documentIds.length || retainedIds.some(id => !revision.documentIds.includes(id))))) {
        throw new Error('Could not verify the saved attachments. Open the new chat to continue.');
      }
      setSelectedConversationId(branch.id);
      setFocusedReplyId(null);
      setActiveWorkspace(null);
      setComposerMode('chat');
      setReferenceInput('');
      setAttachedDocumentIds(retainedIds);
      setMobileMenuOpen(false);
      followLatest.current = true;
      setAwayFromLatest(false);
      setMessages(continued);
      await streamReply({
        replyId: crypto.randomUUID(),
        conversationId: branch.id,
        history: continued,
        options: { model: branch.model, ...(revision && retainedIds.length ? { documentIds: retainedIds } : {}), ...(directionIndex !== undefined ? { ideaDirectionMessageId: continued.at(-1)?.id } : {}) },
      });
      await refreshConversations().catch(() => undefined);
    } catch (caught) {
      setError(chatErrorText(caught));
    } finally {
      submitInProgress.current = false;
      setPendingMode(null);
    }
  }

  async function copyReply(message: Message) {
    setCopiedMessageId(null);
    setChatActionStatus('');
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedMessageId(message.id);
      setChatActionStatus('Reply copied.');
    } catch {
      setChatActionStatus('Clipboard access failed. Select the reply text to copy it.');
    }
  }

  function downloadConversation() {
    const title = (activeConversation?.title ?? 'ChatOTL conversation').replace(/\s+/g, ' ').trim();
    const filename = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60);
    const transcript = [title, ...messages.filter(({ id }) => !id.startsWith('stream-')).map(({ role, content, metadata }) => {
      const sources = webSourcesFromMetadata(metadata);
      const sourceLines = sources.map(({ title, url }, index) => `[${index + 1}] ${title} — ${url}`);
      return [`${role === 'user' ? 'You' : 'ChatOTL'}:\n${content}`, ...sourceLines].join('\n');
    })].join('\n\n');
    const url = URL.createObjectURL(new Blob([transcript + '\n'], { type: 'text/plain;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `${filename || 'chatotl-conversation'}.txt`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setChatActionStatus('Conversation download started.');
  }

  function stopReply() {
    if (!replyController.current) return;
    replyController.current.abort();
    setCanStopReply(false);
    composerRef.current?.focus();
  }

  async function streamReply(request: ChatReplyRequest) {
    const { replyId, conversationId, history, options } = request;
    const controller = new AbortController();
    replyController.current = controller;
    setCanStopReply(true);
    setReplyStopped(false);
    let retryAllowed = true;
    let streamStarted = false;
    let requestRef: string | undefined;
    const placeholder: Message = {
      id: 'stream-' + replyId,
      role: 'assistant',
      content: '',
      created_at: new Date().toISOString(),
    };
    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/x-ndjson',
        },
        body: JSON.stringify({
          conversationId,
          replyId,
          ...options,
          messages: history.map(({ role, content }) => ({ role, content })),
        }),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => null);
        const upgrade = isUpgradeRequired(response.status, data);
        setUpgradeRequired(upgrade);
        retryAllowed = !upgrade && (response.status === 422 || response.status === 429 || response.status >= 500);
        throw new Error(data?.error ?? 'Chat request failed.');
      }
      streamStarted = true;
      requestRef = safeRequestRef(response.headers.get('x-vercel-id'));
      if (!response.body) throw new Error('The server returned no response stream.');
      let accumulated = '';
      const reply = await readChatReply(response.body, (token) => {
        accumulated += token;
        setMessages([...history, { ...placeholder, content: accumulated }]);
      }, controller.signal);
      setMessages([...history, reply]);
      if (autoReadResponses && reply.content.trim()) speakReply(reply.content);
    } catch (caught) {
      setMessages(history);
      if (retryAllowed || controller.signal.aborted) setFailedReply(request);
      if (controller.signal.aborted) {
        setReplyStopped(true);
        return;
      }
      if (streamStarted) emitDebugEvent(caught instanceof ChatReplyDebugError ? caught.debugCode : 'CHAT_STREAM_FAILED', { requestRef });
      throw caught;
    } finally {
      replyController.current = null;
      setCanStopReply(false);
    }
  }

  async function retryReply() {
    if (!replyToRetry || submitInProgress.current || isLoading || historyLoading || fusionBusy) return;
    submitInProgress.current = true;
    setPendingMode('chat');
    setError(null);
    setUpgradeRequired(false);
    try {
      const { data: latest, error: latestError } = await supabase.from('messages')
        .select('id')
        .eq('conversation_id', replyToRetry.conversationId)
        .order('created_at', { ascending: false })
        .limit(1)
        .maybeSingle();
      if (latestError) throw new Error('Could not check this chat. Please try again.');
      setFailedReply(null);
      setReplyStopped(false);
      if (latest?.id !== replyToRetry.history.at(-1)?.id && latest?.id !== replyToRetry.replyId) {
        setError('This chat has newer messages. Open it again to see them.');
        return;
      }

      await streamReply(replyToRetry);
      await refreshConversations().catch(() => undefined);
    } catch (caught) {
      setError(chatErrorText(caught));
    } finally {
      submitInProgress.current = false;
      setPendingMode(null);
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    const originalInput = input;
    const mode = composerMode;
    const content = originalInput.trim();
    if (!content || submitInProgress.current || historyLoading || !userId) return;
    const length = composerLengthState(originalInput, mode);
    if (length.over) {
      setError('Shorten your message to ' + length.limit.toLocaleString('en-US') + ' characters before sending.');
      return;
    }
    let referencePlugin: { id: ReferencePluginId; input: string } | undefined;
    if (isReferencePlugin(mode)) {
      if (!readReferenceLookup(mode, referenceInput)) {
        setError(REFERENCE_PLUGINS[mode].inputError);
        return;
      }
      referencePlugin = { id: mode, input: referenceInput.trim() };
    }

    submitInProgress.current = true;
    let messageSaved = false;
    let submissionDraftKey = draftKey;
    setPendingMode(mode);
    setError(null);
    setFailedReply(null);
    setReplyStopped(false);
    setUpgradeRequired(false);
    setInput('');

    try {
      if (mode === 'team') {
        const previous = teamLaunchRef.current;
        const launchId = previous?.goal === content ? previous.id : crypto.randomUUID();
        teamLaunchRef.current = { goal: content, id: launchId };
        const workspace = await launchTwoAiWorkspace(content, launchId);
        teamLaunchRef.current = null;
        setComposerMode('chat');
        router.push('/workspaces?project=' + encodeURIComponent(workspace.id));
        return;
      }

      let conversationId = selectedConversationId;

      if (!conversationId) {
        const { data: conversation, error: createConversationError } = await supabase
          .from('conversations')
          .insert({
            user_id: userId,
            title: deriveTitle(content),
            model: draftModel,
          })
          .select('id,title,model,updated_at')
          .single();

        if (createConversationError || !conversation) {
          throw createConversationError ?? new Error('Could not create the conversation.');
        }

        conversationId = conversation.id as string;
        const createdDraftKey = conversationDraftKey(userId, conversationId);
        setDrafts(current => moveConversationDraft(current, draftKey, createdDraftKey));
        submissionDraftKey = createdDraftKey;
        setSelectedConversationId(conversationId);
        setConversations((current) => [conversation as Conversation, ...current]);
      }

      const { data: userMessage, error: userMessageError } = await supabase
        .from('messages')
        .insert({
          conversation_id: conversationId,
          user_id: userId,
          role: 'user',
          content,
        })
        .select('id,role,content,created_at,model')
        .single();

      if (userMessageError || !userMessage) {
        throw userMessageError ?? new Error('Could not save your message.');
      }

      const nextMessages: Message[] = [...messages, userMessage as Message];
      messageSaved = true;
      followLatest.current = true;
      setAwayFromLatest(false);
      setMessages(nextMessages);

      if (mode === 'image') {
        const response = await fetch('/api/images', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            conversationId,
            userMessageId: userMessage.id,
            prompt: content,
            width: 1024,
            height: 1024,
          }),
        });

        const data = await response.json();
        if (!response.ok) {
          setUpgradeRequired(isUpgradeRequired(response.status, data));
          throw new Error(data.error ?? 'Image generation failed.');
        }

        const assistantMessage = data.message as Message;
        if (!assistantMessage?.id) throw new Error('ChatOTL returned an invalid image message.');
        setMessages([
          ...nextMessages,
          {
            ...assistantMessage,
            image_url: data.image?.url ?? null,
          },
        ]);
      } else {
        await streamReply({
          replyId: crypto.randomUUID(),
          conversationId,
          history: nextMessages,
          options: {
            model: activeConversation?.model ?? draftModel,
            documentIds: attachedDocumentIds,
            webSearch: mode === 'web',
            workspaceId: activeWorkspace?.id,
            referencePlugin,
          },
        });
      }

      await refreshConversations().catch(() => undefined);
    } catch (caught) {
      if (caught instanceof WorkspaceLaunchError) setUpgradeRequired(caught.upgradeRequired);
      if (!messageSaved) setDrafts(current => writeConversationDraft(current, submissionDraftKey, readConversationDraft(current, submissionDraftKey) || originalInput));
      setError(chatErrorText(caught));
    } finally {
      submitInProgress.current = false;
      setPendingMode(null);
    }
  }

  return (
    <main ref={workspaceRef} className="chat-workspace grid h-dvh grid-cols-1 grid-rows-[minmax(0,1fr)] bg-ink text-white md:grid-cols-[17rem_minmax(0,1fr)]">
      {mobileMenuOpen && (
        <button type="button" tabIndex={-1} aria-label="Close conversation menu" onClick={() => setMobileMenuOpen(false)} className="fixed inset-0 z-30 bg-black/70 md:hidden" />
      )}
      <aside ref={sidebarRef} id="chat-conversation-sidebar" role={mobileDrawerActive ? "dialog" : undefined} aria-modal={mobileDrawerActive ? true : undefined} aria-label="Conversations" className={`${mobileMenuOpen ? 'flex' : 'hidden'} fixed inset-y-0 left-0 z-40 w-[min(85vw,300px)] flex-col border-r border-white/10 chat-sidebar bg-panel p-4 shadow-2xl md:static md:z-auto md:flex md:w-auto md:bg-panel md:shadow-none`}>
        <div className="mb-4 flex shrink-0 items-center justify-between gap-2">
          <Link href="/" aria-label="ChatOTL home" className="inline-flex w-fit"><Brand /></Link>
          <button ref={menuCloseRef} type="button" aria-label="Dismiss conversations" onClick={() => setMobileMenuOpen(false)} className="grid h-11 w-11 place-items-center rounded-xl border border-white/10 md:hidden"><X size={19} aria-hidden="true" /></button>
        </div>

        <div className="mb-4 grid grid-cols-[1fr_auto] gap-2">
          <button
            type="button"
            onClick={newChat}
            disabled={isLoading || fusionBusy}
            className="chat-new-conversation flex min-h-12 items-center justify-center gap-2 rounded-xl px-4 py-3 font-semibold disabled:opacity-50"
          >
            <Plus size={18} /> New chat
          </button>
          <button
            type="button"
            onClick={() => {
              setFusionMode((current) => !current);
              setFusionIds([]);
              setError(null);
            }}
            aria-label="Combine conversations"
            className={`grid h-12 w-12 place-items-center rounded-2xl border ${
              fusionMode ? 'border-teal-200 bg-teal-200 text-slate-950' : 'border-white/10 bg-white/5 text-slate-300'
            }`}
          >
            <Layers3 size={18} />
          </button>
        </div>

        {fusionMode && (
          <div className="mb-3 rounded-2xl border border-teal-300/20 bg-teal-300/5 p-3 text-xs text-teal-100">
            Select 2–5 chats, then combine them into one context-aware conversation.
          </div>
        )}

        <div className="chat-history-search mb-4 flex min-h-11 items-center gap-2 rounded-xl border border-white/10 px-3 text-sm text-slate-400">
          <Search size={16} aria-hidden="true" className="shrink-0" />
          <input
            ref={historySearchRef}
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            className="min-w-0 w-full bg-transparent outline-none"
            aria-label="Search conversations"
            placeholder="Search conversations"
          />
          {search && <button type="button" aria-label="Clear conversation search" onClick={() => { setSearch(''); historySearchRef.current?.focus(); }} className="grid h-11 w-11 shrink-0 place-items-center rounded-md hover:bg-white/10"><X size={15} aria-hidden="true" /></button>}
        </div>

        <div className="min-h-0 flex-1 space-y-1 overflow-y-auto text-sm">
          {userId && plugins.workspaces && (desktopSidebarOpen || mobileMenuOpen) && <TwoAiProjects key={userId} />}
          <div className="chat-history-label"><span>Conversations</span><span role="status" aria-label={`${filteredConversations.length} conversations`}>{filteredConversations.length}</span></div>
          {historyLoading && conversations.length === 0 ? (
            <p className="px-2 py-3 text-xs text-slate-400">Loading history…</p>
          ) : filteredConversations.length === 0 ? (
            <p className="px-2 py-3 text-xs text-slate-400">{search.trim() ? 'No matching conversations.' : 'No conversations yet.'}</p>
          ) : (
            historyGroups.map(group => (
              <section key={group.period} aria-labelledby={'history-group-' + group.period} className="chat-history-group">
                <h2 id={'history-group-' + group.period} className="chat-history-period">{group.label}</h2>
                {group.entries.map((conversation) => {
              const fusionSelected = fusionIds.includes(conversation.id);
              return (
                <button
                  key={conversation.id}
                  type="button"
                  aria-current={!fusionMode && selectedConversationId === conversation.id ? 'true' : undefined}
                  aria-pressed={fusionMode ? fusionSelected : undefined}
                  disabled={isLoading || fusionBusy}
                  onClick={() =>
                    fusionMode
                      ? toggleFusionConversation(conversation.id)
                      : void loadConversation(conversation.id)
                  }
                  className={`chat-history-row flex min-h-11 w-full items-center gap-2 rounded-xl px-3 py-2 text-left transition ${
                    fusionSelected || (!fusionMode && selectedConversationId === conversation.id)
                      ? 'bg-white/10 text-white'
                      : 'text-slate-300 hover:bg-white/5'
                  }`}
                >
                  {fusionMode && (
                    <span className={`grid h-5 w-5 flex-none place-items-center rounded-md border ${fusionSelected ? 'border-teal-200 bg-teal-200 text-slate-950' : 'border-white/20'}`}>
                      {fusionSelected && <Check size={13} />}
                    </span>
                  )}
                  {!fusionMode && <MessageSquare size={15} className="shrink-0" aria-hidden="true" />}
                  <span className="block min-w-0 truncate" title={conversation.title}>{conversation.title}</span>
                  {!fusionMode && readConversationDraft(drafts, conversationDraftKey(userId, conversation.id)).trim() && <span aria-hidden="true" title="Unsent draft" className="ml-auto shrink-0 rounded-full border border-white/20 px-1.5 text-[10px] text-slate-300">Draft</span>}
                </button>
              );
                })}
              </section>
            ))
          )}
        </div>

        {fusionMode && (
          <button
            type="button"
            onClick={() => void combineSelected()}
            disabled={fusionIds.length < 2 || fusionBusy}
            className="mt-3 flex items-center justify-center gap-2 rounded-2xl bg-teal-200 px-4 py-3 text-sm font-semibold text-slate-950 disabled:opacity-40"
          >
            {fusionBusy ? <Loader2 size={16} className="animate-spin" /> : <Layers3 size={16} />}
            Combine {fusionIds.length ? `(${fusionIds.length})` : ''}
          </button>
        )}

        <div className="mt-4 border-t border-white/10 pt-3">
          {plugins.workspaces && (
            <Link href="/workspaces" className="flex items-center gap-2 rounded-2xl px-3 py-2 text-sm text-slate-300 hover:bg-white/10">
              <Folder size={16} aria-hidden="true" /> Workspaces
            </Link>
          )}
          <Link href="/pricing" className="flex items-center gap-2 rounded-2xl px-3 py-2 text-sm text-slate-300 hover:bg-white/10">
            <CreditCard size={16} /> Plans & pricing
          </Link>
          <Link href="/settings" className="flex items-center gap-2 rounded-2xl px-3 py-2 text-sm text-slate-300 hover:bg-white/10">
            <Settings size={16} /> Settings
          </Link>
        </div>
      </aside>

      <section inert={mobileDrawerActive} className="flex min-h-0 min-w-0 flex-col">
        <header className="chat-topbar flex min-h-16 shrink-0 items-center justify-between gap-1 border-b border-white/10 px-2 sm:gap-2 sm:px-5">
          <button ref={menuTriggerRef} type="button" onClick={() => setMobileMenuOpen(true)} aria-label="Open conversations" aria-expanded={mobileDrawerActive} aria-controls="chat-conversation-sidebar" className="grid h-11 w-11 shrink-0 place-items-center rounded-xl border border-white/10 text-slate-200 md:hidden"><Menu size={19} /></button>
          <div className="chat-topbar-title min-w-0 flex-1">
            <h1 className="truncate font-semibold">{activeWorkspace?.title ?? activeConversation?.title ?? 'New conversation'}</h1>
          </div>
          <div className="chat-topbar-actions flex shrink-0 items-center gap-1 sm:gap-2">
            {activeConversation && !activeWorkspace && <button type="button" onClick={openRename}
              disabled={isLoading || historyLoading || fusionBusy} aria-label="Rename conversation" title="Rename conversation"
              aria-haspopup="dialog" className="chat-header-action"><Pencil size={17} aria-hidden="true" /></button>}
            <button type="button" onClick={downloadConversation}
              disabled={historyLoading || !messages.some(({ id }) => !id.startsWith('stream-'))}
              title="Download conversation" aria-label="Download conversation"
              className="grid h-10 w-10 place-items-center rounded-xl border border-white/10 text-slate-300 hover:bg-white/10 disabled:opacity-40">
              <Download size={17} aria-hidden="true" />
            </button>
            <Link href="/pricing" className="hidden rounded-full border border-white/10 px-3 py-1 text-xs text-slate-300 sm:inline">Plans</Link>
            <label className="sr-only" htmlFor="chat-model-select">Chat response model</label>
            <select
              id="chat-model-select"
              aria-label="Chat response model"
              value={selectedModel}
              onChange={(event) => void changeChatModel(event.target.value)}
              disabled={modelUpdating || isLoading || historyLoading || fusionBusy}
              className="min-w-0 max-w-24 rounded-xl border border-white/10 bg-panel px-2 py-2 text-xs text-slate-100 outline-none focus:border-teal-200/50 disabled:opacity-50 sm:max-w-48 sm:px-3"
            >
              {!CHAT_MODEL_OPTIONS.some((option) => option.value === selectedModel) && (
                <option value={selectedModel}>{chatModelLabel(selectedModel)}</option>
              )}
              {CHAT_MODEL_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>{option.label}</option>
              ))}
            </select>
          </div>
        </header>
        {selectedModel === OTL_NANO53_PREVIEW_MODEL && (
          <aside role="note" aria-label="OTL Nano53 experimental warning"
            className="border-b border-amber-300/20 bg-amber-300/[.08] px-4 py-3 text-xs leading-5 text-amber-100 sm:px-5">
            <strong className="mr-1">OTL Nano53 · Experimental preview.</strong>
            {OTL_NANO53_PREVIEW_WARNING} This candidate is not yet trained on an independently approved external corpus, and its inference service is not connected yet.
          </aside>
        )}
        <dialog ref={renameDialog} className="plugin-dialog chat-management-dialog" aria-labelledby="rename-chat-title"
          onCancel={event => { if (renameBusyRef.current) event.preventDefault(); }}>
          <form onSubmit={saveConversationName}>
            <h2 id="rename-chat-title">Rename conversation</h2>
            <p>Choose a name that makes this chat easier to find.</p>
            <label htmlFor="conversation-name">Conversation name</label>
            <input id="conversation-name" value={renameTitle} maxLength={MAX_CONVERSATION_TITLE} disabled={renameBusy}
              onChange={event => setRenameTitle(event.target.value)} />
            {renameError && <p role="alert" className="text-red-200">{renameError}</p>}
            <div className="chat-management-actions">
              <button type="button" disabled={renameBusy} onClick={() => renameDialog.current?.close()}>Cancel</button>
              <button type="submit" disabled={renameBusy || !normalizeConversationTitle(renameTitle)}>{renameBusy ? 'Saving…' : 'Save name'}</button>
            </div>
          </form>
        </dialog>
        <dialog ref={revisionDialog} className="plugin-dialog chat-management-dialog" aria-labelledby="revise-chat-title">
          <form onSubmit={submitRevision}>
            <h2 id="revise-chat-title">{revisionTarget?.mode === 'regenerate' ? 'Regenerate in a new chat' : 'Edit message in a new chat'}</h2>
            <p>Your original conversation stays unchanged. The new chat copies earlier text and sends one new AI request using your normal message allowance. Active plugins and generated images are not copied.</p>
            {revisionTarget?.mode === 'edit' && <>
              <label htmlFor="revision-text">Revised message</label>
              <textarea id="revision-text" value={revisionText} maxLength={MAX_REVISION_TEXT} rows={5}
                onChange={event => setRevisionText(event.target.value)} />
            </>}
            {attachedDocuments.length > 0 && (
              <fieldset className="revision-file-picker">
                <legend>Include selected files (optional)</legend>
                <p>Choose up to eight currently attached, ready files. These may differ from the files used in the original reply.</p>
                {attachedDocuments.map(document => (
                  <label key={document.id} className="revision-file-option">
                    <input type="checkbox" checked={revisionFiles.includes(document.id)}
                      disabled={!revisionFiles.includes(document.id) && revisionFiles.length >= 8}
                      onChange={event => setRevisionFiles(current => event.target.checked ? [...current, document.id].slice(0, 8) : current.filter(id => id !== document.id))} />
                    <span>{document.name}</span>
                  </label>
                ))}
                <p role="status">{revisionFiles.length} of 8 selected</p>
              </fieldset>
            )}
            <div className="chat-management-actions">
              <button type="button" onClick={() => revisionDialog.current?.close()}>Cancel</button>
              <button type="submit" disabled={!revisionTarget || isLoading || historyLoading || (revisionTarget.mode === 'edit' && (!revisionText.trim() || revisionText.trim() === revisionTarget.message.content.trim()))}>
                {revisionTarget?.mode === 'regenerate' ? 'Regenerate reply' : 'Create revised chat'}
              </button>
            </div>
          </form>
        </dialog>

        {previousIdea && previousIdea.conversationId !== selectedConversationId && (
          <div className="shrink-0 border-b border-white/10 px-3 sm:px-5">
            <button type="button" disabled={isLoading || historyLoading || fusionBusy}
              onClick={() => void loadConversation(previousIdea.conversationId, { replyId: previousIdea.replyId })}
              className="inline-flex min-h-10 items-center gap-2 rounded-md px-2 text-sm text-teal-200 hover:bg-white/5 disabled:opacity-50">
              <ArrowLeft size={16} aria-hidden="true" /> Previous idea options
            </button>
          </div>
        )}

        <div className="chat-transcript-shell">
        <div ref={transcriptRef} onScroll={trackTranscriptScroll} role="region" aria-label="Conversation messages" tabIndex={0}
          className="chat-scrollbar h-full min-h-0 overflow-y-auto px-4 py-6 sm:px-6">
          {historyLoading ? (
            <div className="mx-auto flex h-full max-w-2xl items-center justify-center gap-2 text-sm text-slate-400">
              <Loader2 className="animate-spin" size={16} /> Loading conversation…
            </div>
          ) : messages.length === 0 ? (
            <div className="chat-welcome mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center py-4 text-center">
              <Brand markOnly />
              <h2>{composerMode === 'image' ? 'What would you like to create?' : 'What’s on your mind?'}</h2>
              {composerMode === 'chat' && !input.trim() && (
                <div className="chat-starters" role="group" aria-label="Suggested first messages">
                  {[
                    ['Learn something', 'Explain a topic step by step and ask me what I already know.'],
                    ['Plan my day', 'Help me plan my day around three priorities and a break.'],
                    ['Write a first draft', 'Help me turn a few rough notes into a clear first draft.'],
                    ['Explore an idea', 'Ask me questions to help me develop an idea I’m considering.'],
                  ].map(([label, prompt]) => (
                    <button key={label} type="button" onClick={() => { setInput(prompt); composerRef.current?.focus(); }}>
                      {label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-5">
              {messages.map((message, messageIndex) => {
                const sources = webSourcesFromMetadata(message.metadata);
                const directions = message.role === 'assistant' ? ideaDirectionsFromMetadata(message.metadata) : [];
                const referenceSource = referencePluginFromMetadata(message.metadata);
                const isIdeaContinuation = (message.metadata as { idea_continuation?: unknown } | null)?.idea_continuation === true;
                return (
                <article
                  key={message.id}
                  className={
                    message.role === 'user'
                      ? 'chat-user-message ml-auto max-w-[85%] rounded-3xl p-4'
                      : `chat-assistant-message w-full max-w-full rounded-2xl border border-transparent p-4 text-slate-100 ${
                        message.id === focusedReplyId ? 'border-teal-200/50' : 'border-transparent'
                      }`
                  }
                >
                  {message.image_url && (
                    <NextImage
                      src={message.image_url}
                      alt={message.content}
                      width={1024}
                      height={1024}
                      unoptimized
                      className="mb-3 h-auto w-full rounded-2xl"
                    />
                  )}
                  {message.role === 'assistant' && !message.image_url ? <ReplyContent content={message.content} /> : <p className="whitespace-pre-wrap break-words leading-7">{message.content}</p>}
                  {sources.length > 0 && (
                    <ol aria-label={referenceSource ? REFERENCE_PLUGINS[referenceSource].label + ' sources' : 'Web sources'} className="mt-3 list-decimal space-y-1 border-t border-white/10 pt-3 pl-5 text-sm">
                      {sources.map(({ url, title }) => (
                        <li key={url}><a href={url} target="_blank" rel="noopener noreferrer nofollow" className="text-teal-200 underline">{title}</a></li>
                      ))}
                    </ol>
                  )}
                  <IdeaDirectionButtons directions={directions}
                    focusId={message.id === focusedReplyId ? 'chat-ideas-' + message.id : undefined}
                    heading={isIdeaContinuation ? 'Choose what to build next' : undefined}
                    description="Each direction starts a separate chat."
                    disabled={isLoading || fusionBusy || historyLoading}
                    onChoose={(_, index) => void branchFrom(message, index)} />
                  {message.role === 'user' && !activeWorkspace && message.content.length <= MAX_REVISION_TEXT && (
                    <div className="chat-message-actions">
                      <button type="button" disabled={isLoading || fusionBusy || historyLoading} onClick={() => openRevision(message, 'edit')}>
                        <Pencil size={14} aria-hidden="true" /> Edit in new chat
                      </button>
                    </div>
                  )}
                  {message.role === 'assistant' && !message.id.startsWith('stream-') && Boolean(message.content) && (
                    <div className="chat-message-actions">
                    <button type="button" onClick={() => void copyReply(message)}
                      className="inline-flex min-h-8 items-center gap-1.5 rounded-md px-2 text-xs text-slate-300 hover:bg-white/10">
                      {copiedMessageId === message.id ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                      {copiedMessageId === message.id ? 'Copied' : 'Copy reply'}
                    </button>
                    <button type="button" onClick={() => void branchFrom(message)}
                      disabled={isLoading || fusionBusy || historyLoading}
                      className="inline-flex min-h-8 items-center gap-1.5 rounded-md px-2 text-xs text-slate-300 hover:bg-white/10 disabled:opacity-40">
                      <GitBranch size={14} aria-hidden="true" /> Branch text from here
                    </button>
                    {!activeWorkspace && !message.image_url && messages[messageIndex - 1]?.role === 'user' && messages[messageIndex - 1].content.length <= MAX_REVISION_TEXT && (
                      <button type="button" disabled={isLoading || fusionBusy || historyLoading} onClick={() => openRevision(messages[messageIndex - 1], 'regenerate')}>
                        <RefreshCw size={14} aria-hidden="true" /> Regenerate in new chat
                      </button>
                    )}
                    </div>
                  )}
                </article>
                );
              })}
              {isLoading && (
                <div className="flex items-center gap-2 text-sm text-slate-400">
                  <Loader2 className="animate-spin" size={16} />
                  {pendingMode === 'image' ? 'Creating your image…' : pendingMode === 'team' ? 'Starting your project…' : 'ChatOTL is thinking…'}
                </div>
              )}
            </div>
          )}
        </div>
        {!historyLoading && messages.length > 0 && awayFromLatest && (
          <button type="button" className="chat-jump-latest" onClick={jumpToLatest} aria-label="Jump to latest message" title="Jump to latest message">
            <ArrowDown size={20} aria-hidden="true" />
          </button>
        )}
        </div>

        {(error || replyStopped) && (
          <div className="flex flex-wrap items-center justify-center gap-x-3 border-t border-red-300/10 bg-red-300/5 px-5 py-2 text-center text-sm text-red-200">
            {error ? <span role="alert">{error}</span> : <span role="status">Reply stopped. Your message was saved.</span>}
            {replyToRetry && (
              <button type="button" onClick={() => void retryReply()} disabled={isLoading || historyLoading || fusionBusy}
                className="min-h-8 rounded-lg border border-red-300/30 px-3 font-semibold hover:bg-red-300/10 disabled:opacity-50">
                Retry reply
              </button>
            )}
            {upgradeRequired && <Link href="/pricing" className="font-semibold underline">View plans</Link>}
          </div>
        )}

        <p role="status" className={chatActionStatus.startsWith('Clipboard access failed') ? 'px-4 py-2 text-center text-sm text-slate-300' : 'sr-only'}>{chatActionStatus}</p>
        <form onSubmit={submit} className="chat-composer-form shrink-0 border-t border-white/10 p-4">
          <div className="mx-auto max-w-3xl">
            {filesLoadError && (
              <div className="mb-2 flex items-center justify-between gap-2 rounded-lg border border-white/10 px-2 text-xs text-slate-400">
                <p role="status">{filesLoading ? 'Retrying saved files…' : 'Saved files could not be loaded. You can keep chatting.'}</p>
                <button type="button" onClick={retryFiles} disabled={filesLoading || uploadingFile || Boolean(deletingDocumentId)} className="min-h-11 shrink-0 px-2 font-semibold text-teal-200 disabled:opacity-50">Retry files</button>
              </div>
            )}
            {recoverableUpload && (
              <div className="mb-2 flex min-w-0 flex-wrap items-center gap-2 rounded-lg border border-amber-300/20 p-2 text-xs text-amber-200">
                <p role="status" className="min-w-0 flex-1 break-all">Registration unconfirmed: {recoverableUpload.name}</p>
                <button type="button" onClick={() => void recoverRegistration(recoverableUpload)}
                  disabled={uploadingFile || filesLoading || Boolean(deletingDocumentId)} className="min-h-11 rounded border border-amber-300/30 px-2 font-semibold disabled:opacity-50">Retry registration</button>
                <button type="button" disabled={uploadingFile} onClick={() => {
                  if (userId && window.confirm('Dismiss retry details? The stored upload will not be deleted.')) rememberRegistration(userId, null);
                }} className="min-h-11 px-2 text-slate-300 disabled:opacity-50">Dismiss</button>
              </div>
            )}
            {attachedDocuments.length > 0 && composerMode !== 'image' && composerMode !== 'team' && (
              <div className="chat-attachment-strip mb-2 flex gap-2 overflow-x-auto" aria-label="Attached files">
                {attachedDocuments.map((document) => (
                  <button
                    type="button"
                    key={document.id}
                    onClick={() => toggleDocument(document.id)}
                    aria-label={`Detach ${document.name}`}
                    className="chat-attachment-card" title={document.name}
                  >
                    <span className="chat-file-icon"><FileText size={19} aria-hidden="true" /></span><span className="min-w-0 text-left"><span className="block truncate font-medium">{document.name}</span><span className="block text-xs text-slate-400">{formatFileSize(document.size_bytes)}</span></span><X size={16} className="shrink-0" aria-hidden="true" />
                  </button>
                ))}
              </div>
            )}

            <dialog ref={savedFilesDialogRef} id="chat-saved-files" className="plugin-dialog chat-saved-files" aria-labelledby="chat-saved-files-title" onClose={() => { setSavedFilesOpen(false); savedFilesTriggerRef.current?.focus(); }}>
              <header><div><h2 id="chat-saved-files-title">Saved files</h2><p className="text-sm text-slate-400">Select up to 8 files to use in this conversation.</p></div><button type="button" className="plugin-close" aria-label="Close saved files" onClick={() => savedFilesDialogRef.current?.close()}><X size={19} aria-hidden="true" /></button></header>
              <label className="chat-history-search mb-3 flex min-h-11 items-center gap-2 rounded-xl border border-white/10 px-3"><Search size={17} aria-hidden="true" /><input ref={savedFileSearchRef} value={savedFileSearch} onChange={event => setSavedFileSearch(event.target.value)} aria-label="Search saved files" placeholder="Search saved files" className="min-w-0 flex-1 bg-transparent text-base outline-none" /></label>
              <div className="chat-saved-file-list" aria-label="Your uploaded files">
                {!visibleSavedFiles.length && <p className="py-5 text-center text-sm text-slate-400">{documents.length ? 'No matching files.' : 'No saved files yet. Use the + button to upload one.'}</p>}
                {visibleSavedFiles.map((document) => {
                  const selected = isReadyDocument(document) && attachedDocumentIds.includes(document.id);
                  const deleting = deletingDocumentId === document.id;
                  return (
                    <div
                      key={document.id}
                      className={`chat-saved-file-row flex min-w-0 items-center rounded-xl border text-sm ${
                        selected
                          ? 'border-teal-300/30 bg-teal-300/10 text-teal-100'
                          : 'border-white/10 bg-white/[.03] text-slate-400'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => toggleDocument(document.id)}
                        disabled={deleting || !isReadyDocument(document) || (!selected && attachedDocumentIds.length >= 8)}
                        aria-pressed={selected}
                        aria-label={document.name}
                        className="flex min-h-12 min-w-0 flex-1 items-center gap-2 px-2.5 py-2 text-left disabled:opacity-40"
                        title={isReadyDocument(document) ? `Attach or detach ${document.name}` : `${document.name}: ${document.status}`}
                      >
                        <FileText size={18} className="flex-none" aria-hidden="true" />
                        <span className="min-w-0 flex-1"><span className="block truncate">{document.name}</span><span className="block text-xs text-slate-400">{formatFileSize(document.size_bytes)}</span></span>
                        {selected && <Check size={17} className="shrink-0" aria-hidden="true" />}
                        {!isReadyDocument(document) && <span className="shrink-0 text-amber-200">{document.status === 'processing' ? 'Processing' : 'Not ready'}</span>}
                      </button>
                      {!isReadyDocument(document) && userId && <button type="button"
                        aria-label={`Recover ${document.name}`} title="Recover saved file"
                        disabled={uploadingFile || filesLoading || Boolean(deletingDocumentId)}
                        onClick={() => void recoverRegistration({
                          id: document.id, name: document.name, sizeBytes: document.size_bytes,
                          mimeType: document.mime_type, storagePath: makeUploadPath(userId, document.id, document.name), conversationId: null,
                        })} className="min-h-11 shrink-0 px-2 text-teal-200 disabled:opacity-40">Recover</button>}
                      <button
                        type="button"
                        onClick={() => void deleteDocument(document)}
                        disabled={Boolean(deletingDocumentId) || uploadingFile || isLoading || filesLoading}
                        aria-label={`Permanently delete ${document.name}`}
                        title={`Permanently delete ${document.name}`}
                        className="grid h-11 w-11 flex-none place-items-center rounded-r-xl text-slate-400 hover:bg-red-400/10 hover:text-red-200 disabled:opacity-40"
                      >
                        {deleting ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />}
                      </button>
                    </div>
                  );
                })}
              </div>
              {savedFilesOpen && error && <p role="alert" className="mt-2 text-sm text-red-200">{error}</p>}
              <footer className="chat-saved-files-footer"><p role="status" className="text-sm text-slate-400">{attachedDocumentIds.length} of 8 selected</p><button type="button" className="chat-new-conversation min-h-11 rounded-xl px-4 font-semibold" onClick={() => savedFilesDialogRef.current?.close()}>Done</button></footer>
            </dialog>

            {reference && (
              <div className="mb-2 flex flex-wrap items-center gap-2 rounded-xl border border-teal-300/20 bg-teal-300/5 px-3 py-2">
                <label htmlFor="chat-reference-input" className="text-sm text-teal-100">{reference.inputLabel}</label>
                <input ref={referenceInputRef} id="chat-reference-input" maxLength={250} value={referenceInput}
                  disabled={isLoading || historyLoading} placeholder={reference.example}
                  onChange={(event) => setReferenceInput(event.target.value)}
                  className="min-w-0 flex-1 rounded-lg border border-white/10 bg-black/25 px-2 py-1.5 text-sm text-white placeholder:text-slate-400" />
              </div>
            )}
            <div className="chat-composer">
              <input
                ref={fileInputRef}
                type="file"
                className="hidden"
                accept=".pdf,.txt,.md,.markdown,.csv,.json,.js,.jsx,.ts,.tsx,.css,.html,.xml,.yaml,.yml,.py,.java,.c,.cpp,.h,.hpp,.sql"
                onChange={(event) => void uploadFile(event)}
              />

              <div className="chat-composer-tools">
              <button type="button" className="chat-attachment-trigger"
                aria-label="Attach a file" title="Attach a file"
                disabled={uploadingFile || filesLoading || isLoading || historyLoading || !userId || attachedDocumentIds.length >= 8}
                onClick={() => {
                  setComposerMode('chat');
                  fileInputRef.current?.click();
                }}>
                {uploadingFile ? <Loader2 size={19} className="animate-spin" aria-hidden="true" /> : <Plus size={23} aria-hidden="true" />}
              </button>
              <button ref={savedFilesTriggerRef} type="button" className="chat-saved-trigger" aria-label="Saved files" title="Saved files" aria-haspopup="dialog" aria-controls="chat-saved-files" disabled={filesLoading || isLoading || historyLoading || !userId || composerMode === 'image' || composerMode === 'team'} onClick={() => { setSavedFileSearch(''); setError(null); savedFilesDialogRef.current?.showModal(); setSavedFilesOpen(true); savedFileSearchRef.current?.focus(); }}><Folder size={19} aria-hidden="true" /></button>
              <button
                type="button"
                className="plugin-trigger flex-none"
                aria-haspopup="dialog"
                aria-controls="chat-plugin-picker"
                disabled={isLoading || historyLoading}
                onClick={() => pluginDialogRef.current?.showModal()}
              >
                <Plug size={17} aria-hidden="true" /> Plugins
              </button>
              </div>
              <dialog ref={pluginDialogRef} id="chat-plugin-picker" className="plugin-dialog max-h-[85dvh] overflow-y-auto" aria-labelledby="chat-plugin-title">
                <header>
                  <h2 id="chat-plugin-title">Plugins</h2>
                  <button type="button" className="plugin-close" aria-label="Close plugins"
                    onClick={() => pluginDialogRef.current?.close()}>
                    <X size={19} aria-hidden="true" />
                  </button>
                </header>
                <div className="plugin-options">
                  <button type="button" aria-pressed={composerMode === 'chat'}
                    onClick={() => {
                      setComposerMode('chat');
                      pluginDialogRef.current?.close();
                      composerRef.current?.focus();
                    }}>
                    <MessageSquare size={18} aria-hidden="true" />
                    <span><strong>Regular chat</strong><small>Ask a question or work through an idea.</small></span>
                    {composerMode === 'chat' && <Check size={16} aria-hidden="true" />}
                  </button>
                  {plugins.webSearch && (
                    <button type="button" aria-pressed={composerMode === 'web'} onClick={() => {
                      setComposerMode('web');
                      pluginDialogRef.current?.close();
                      composerRef.current?.focus();
                    }}>
                      <Globe size={18} aria-hidden="true" />
                      <span><strong>Web Search</strong><small>Send your current message to an external search provider for sources.</small></span>
                      {composerMode === 'web' && <Check size={16} aria-hidden="true" />}
                    </button>
                  )}
                  {plugins.referencePlugins.map((id) => {
                    const tool = REFERENCE_PLUGINS[id];
                    const Icon = REFERENCE_PLUGIN_ICONS[id];
                    return (
                      <button key={id} type="button" aria-pressed={composerMode === id} onClick={() => {
                        pluginDialogRef.current?.close();
                        if (composerMode === id) referenceInputRef.current?.focus();
                        else {
                          setReferenceInput('');
                          setComposerMode(id);
                        }
                      }}>
                        <Icon size={18} aria-hidden="true" />
                        <span><strong>{tool.label}</strong><small>{tool.description}</small></span>
                        {composerMode === id && <Check size={16} aria-hidden="true" />}
                      </button>
                    );
                  })}
                  {plugins.collaborativeRuns && (
                    <button type="button" aria-pressed={composerMode === 'team'} onClick={() => {
                      setComposerMode('team');
                      pluginDialogRef.current?.close();
                      composerRef.current?.focus();
                    }}>
                      <Users size={18} aria-hidden="true" />
                      <span><strong>Build with two AIs</strong><small>Send one prompt. The Builder and Reviewer plan it together, then build and refine it.</small></span>
                      {composerMode === 'team' && <Check size={16} aria-hidden="true" />}
                    </button>
                  )}
                  {plugins.imageGeneration && (
                  <button type="button" aria-pressed={composerMode === 'image'}
                    onClick={() => {
                      setComposerMode('image');
                      pluginDialogRef.current?.close();
                      composerRef.current?.focus();
                    }}>
                    <ImageIcon size={18} aria-hidden="true" />
                    <span><strong>Image generation</strong><small>Create an image from a prompt. Pro and Unlimited.</small></span>
                    {composerMode === 'image' && <Check size={16} aria-hidden="true" />}
                  </button>
                  )}
                </div>
              </dialog>

              <textarea
                ref={composerRef}
                aria-label={composerMode === 'image' ? 'Image prompt' : composerMode === 'team' ? 'Project brief' : 'Chat message'}
                aria-describedby={composerLength.near ? 'composer-limit-note composer-mode-note' : 'composer-mode-note'}
                aria-invalid={composerLength.over || undefined}
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && (event.metaKey || event.ctrlKey) && !event.nativeEvent.isComposing && event.nativeEvent.keyCode !== 229) {
                    event.preventDefault();
                    if (!isLoading && !historyLoading && !composerLength.over && input.trim() && userId && (!reference || referenceInput.trim())) {
                      event.currentTarget.form?.requestSubmit();
                    }
                  }
                }}
                rows={1}
                placeholder={composerMode === 'image' ? 'Describe the image you want to create…' : composerMode === 'team' ? 'Describe what you want the AIs to build…' : composerMode === 'web' ? 'Search the web…' : 'Ask ChatOTL anything…'}
                className="max-h-40 min-h-10 min-w-0 flex-1 resize-none bg-transparent px-2 py-2 text-base text-white outline-none placeholder:text-slate-400"
              />
              {canStopReply ? (
                <button key="stop-reply" type="button" aria-label="Stop reply" title="Stop reply" onClick={stopReply}
                  className="chat-send grid h-11 w-11 flex-none place-items-center rounded-full bg-teal-200 text-slate-950">
                  <Square size={16} fill="currentColor" aria-hidden="true" />
                </button>
              ) : (
              <button
                key="send-reply"
                type="submit"
                aria-label={composerMode === 'image' ? 'Generate image' : composerMode === 'team' ? 'Start two-AI run' : 'Send message'}
                disabled={isLoading || historyLoading || composerLength.over || !input.trim() || (Boolean(reference) && !referenceInput.trim()) || !userId}
                className={`chat-send grid h-11 w-11 flex-none place-items-center rounded-full text-slate-950 disabled:cursor-not-allowed disabled:opacity-40 ${composerMode === 'image' ? 'bg-violet-300' : 'bg-teal-200'}`}
              >
                {isLoading ? <Loader2 className="animate-spin" size={18} /> : <ArrowUp size={18} />}
              </button>
              )}
            </div>
            {composerLength.near && <p id="composer-limit-note" className={`mt-2 text-center text-xs ${composerLength.over ? 'text-red-200' : 'text-slate-400'}`}>
              {composerLength.over ? 'Shorten your message by ' + (composerLength.count - composerLength.limit).toLocaleString('en-US') + ((composerLength.count - composerLength.limit) === 1 ? ' character. ' : ' characters. ') + 'Your draft is preserved. ' : ''}
              {composerLength.count.toLocaleString('en-US')} / {composerLength.limit.toLocaleString('en-US')} characters
            </p>}
            {uploadingFile && <p role="status" className="mt-2 text-center text-xs text-teal-200">Uploading and processing file…</p>}
            <p id="composer-mode-note" className="mt-2 text-center text-[11px] text-slate-400">
              {composerMode === 'image'
                ? 'Image generation uses FLUX.2 and requires Pro or Unlimited.'
                : composerMode === 'team'
                  ? 'Send your brief to the Builder and Reviewer. Two-AI runs require Pro or Unlimited.'
                  : composerMode === 'web'
                  ? 'Web Search is on. Your current message is sent to an external search provider.'
                  : selectedModel === OTL_NANO53_PREVIEW_MODEL
                    ? 'Experimental model selected. Its output may be unreliable, and the preview will not fall back to DeepSeek.'
                    : reference
                      ? 'Lookup data comes from ' + reference.provider + '. Your chat question goes to ' + chatModelLabel(selectedModel) + '.'
                      : attachedDocumentIds.length
                      ? `${attachedDocumentIds.length} file${attachedDocumentIds.length === 1 ? '' : 's'} attached for grounded answers.`
                    : 'Attach files for grounded answers. ChatOTL can cite the retrieved file chunks it uses.'}
            </p>
          </div>
        </form>
      </section>
    </main>
  );
}
