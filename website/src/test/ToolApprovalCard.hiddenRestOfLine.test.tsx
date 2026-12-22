/**
 * The approval card's warning that a credential was masked together with the
 * rest of its line: shown when the command box or the call's input holds that
 * tag, so a person never allows a call without knowing part of it is hidden,
 * and never for the tag that masks the value alone.
 */
import { describe, it, expect, vi } from 'vitest'
import { screen } from '@testing-library/react'
import { renderWithProviders, createTestStore } from './helpers'
import ChatInput from '../components/ChatInput'
import { defaultProps, stateWithApproval } from './approvalCardFixtures'

vi.mock("@radix-ui/react-dropdown-menu", async () => await import("./__mocks__/@radix-ui/react-dropdown-menu"))

const AFTER = "$env:API_KEY = '[REDACTED: credential and text after it]"
const warning = () => screen.queryByTestId('approval-hidden-rest-of-line')
const shell = (command: string) => ({ full_command: command, tool_input: JSON.stringify({ command }) })

function mountWith(meta: Record<string, unknown>) {
  const state = stateWithApproval()
  Object.assign(state.chat!.messages[1].meta!, meta)
  renderWithProviders(<ChatInput {...defaultProps} />, { store: createTestStore(state) })
}

describe('the approval card warning for a line hidden after a credential', () => {
  it.each([
    ['a shell command', shell(AFTER)],
    ['a tool call whose input', {
      is_shell: '', tool_kind: 'other', tool_name: 'run_script', mcp_server: 'scripts',
      full_command: undefined, base_command: undefined, tool_input: JSON.stringify({ script: AFTER }),
    }],
  ])('shows under %s that holds the tag', (_what, meta) => {
    mountWith(meta)
    expect(warning()?.textContent).toBe('A credential and the rest of its line are hidden, so this may run more than is shown.')
  })

  it('stays away when only the value is masked', () => {
    mountWith(shell("$env:API_KEY = '[REDACTED: credential]'; Remove-Item -Recurse -Force ./build"))
    expect(warning()).toBeNull()
    expect(screen.getByTestId('approval-command').textContent).toContain('Remove-Item -Recurse -Force ./build')
  })
})
