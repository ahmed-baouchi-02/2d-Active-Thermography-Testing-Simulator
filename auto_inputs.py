import sys


def make_input_reader(sentinel="MANUAL", manual_indices=None):
  """
    Reads automated answers from redirected stdin (`python main_program.py < inputs.txt`)
    using an explicit sentinel token (`MANUAL`) to switch to the console (`CON`)
    for manual entry. Does not treat blank lines as a trigger.
    """
  manual_indices = set(manual_indices or [])
  stdin_is_tty = sys.stdin.isatty()
  stdin_done = stdin_is_tty
  prompt_count = 0

  con_in = None
  if not stdin_is_tty and sys.platform == "win32":
    try:
      con_in = open("CON", "r", encoding=sys.stdin.encoding or "utf-8")
    except OSError:
      con_in = None

  def _read_manual(prompt):
    if con_in is not None:
      sys.stdout.write(prompt)
      sys.stdout.flush()
      line = con_in.readline()
      return "" if line == "" else line.rstrip("\r\n")
    return input(prompt)

  def smart_input(prompt=""):
    nonlocal stdin_done, prompt_count
    idx = prompt_count
    prompt_count += 1

    # Optional: force specific 0-based prompt numbers to always be manual
    if idx in manual_indices:
      return _read_manual(prompt)

    if not stdin_done:
      raw = sys.stdin.readline()
      if raw == "":
        # Reached end of redirected file; fall back to manual typing for remaining prompts
        stdin_done = True
      else:
        value = raw.rstrip("\r\n")
        if value.strip() == sentinel:
          return _read_manual(prompt)
        sys.stdout.write(f"{prompt}{value}\n")
        sys.stdout.flush()
        return value

    return _read_manual(prompt)

  return smart_input