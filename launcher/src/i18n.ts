import { extraLocales, zhCNExtra } from './locales/extra'
import { zhCN } from './locales/zh-CN'
import type { Language } from './types'

export const LAUNCHER_LANGUAGES: readonly [Language, string][] = [
  ['en', 'English'],
  ['zh-CN', '简体中文'],
  ['zh-TW', '繁體中文'],
  ['es', 'Español'],
  ['pt-BR', 'Português (Brasil)'],
  ['fr', 'Français'],
  ['de', 'Deutsch'],
  ['ru', 'Русский'],
  ['it', 'Italiano'],
  ['pl', 'Polski'],
  ['tr', 'Türkçe'],
  ['ko', '한국어'],
]

const SUPPORTED = new Set<string>(LAUNCHER_LANGUAGES.map(([code]) => code))
const ZH_CN_MERGED: Record<string, string> = { ...zhCN, ...zhCNExtra }

type Table = Readonly<Record<string, string>>

// Machine-drafted full tables (locales/<code>.ts), loaded on demand so only the chosen language is parsed.
// The hand-written extra.ts entries are layered on top and win on overlap.
const FULL_TABLES: Partial<Record<Language, () => Promise<Table>>> = {
  'zh-TW': () => import('./locales/zh-TW').then(m => m.zhTW),
  es: () => import('./locales/es').then(m => m.es),
  'pt-BR': () => import('./locales/pt-BR').then(m => m.ptBR),
  fr: () => import('./locales/fr').then(m => m.fr),
  de: () => import('./locales/de').then(m => m.de),
  ru: () => import('./locales/ru').then(m => m.ru),
  it: () => import('./locales/it').then(m => m.it),
  pl: () => import('./locales/pl').then(m => m.pl),
  tr: () => import('./locales/tr').then(m => m.tr),
  ko: () => import('./locales/ko').then(m => m.ko),
}
const merged: Partial<Record<Language, Record<string, string>>> = {}

let language: Language = 'en'

export function setLanguage(value: unknown): Language {
  language = typeof value === 'string' && SUPPORTED.has(value) ? (value as Language) : 'en'
  document.documentElement.lang = language
  return language
}

/** Loads the full table for `value` (if it has one), then makes it the active language. */
export async function loadLanguage(value: unknown): Promise<Language> {
  const code = typeof value === 'string' && SUPPORTED.has(value) ? (value as Language) : 'en'
  const load = FULL_TABLES[code]
  if (load && !merged[code]) {
    try {
      merged[code] = { ...(await load()), ...extraLocales[code] }
    } catch {
      // Keep the extra.ts entries if the chunk fails to load; English covers the rest.
    }
  }
  return setLanguage(code)
}

export function getLanguage(): Language {
  return language
}

function lookup(source: string): string {
  if (language === 'en') return source
  if (language === 'zh-CN') {
    return Object.hasOwn(ZH_CN_MERGED, source) ? ZH_CN_MERGED[source] : source
  }
  const table = merged[language] ?? extraLocales[language]
  return table && Object.hasOwn(table, source) ? table[source] : source
}

/** Translates `source` into the active launcher language, falling back to English. */
export function t(source: string, ...args: (string | number)[]): string {
  const text = lookup(source)
  return args.length ? text.replace(/\{(\d+)\}/g, (key, index) => String(args[Number(index)] ?? key)) : text
}
