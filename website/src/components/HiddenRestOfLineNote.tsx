import { i18nT } from '../i18n/t'
import { hidesTextAfterCredential } from '../utils/sanitize'

/** The line an approval card shows before its answers when the call it asks
 *  for holds, in any of *texts* (its command, input, a security rule's
 *  command), a credential the redactor masked together with the rest of its
 *  line (`hidesTextAfterCredential`): what the call does after it is hidden,
 *  so no one allows it without knowing. Every card says it in the same words;
 *  nothing when no text holds that tag. */
export function HiddenRestOfLineNote({ texts, className, testId }: {
  texts: readonly (string | null | undefined)[]
  className: string
  testId?: string
}) {
  if (!texts.some(text => hidesTextAfterCredential(text))) return null
  return <p role="note" className={className} data-testid={testId}>{i18nT('components.chatInput.approval_hidden_rest_of_line')}</p>
}
