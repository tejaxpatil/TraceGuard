from __future__ import annotations

from pathlib import Path
import shutil


def main() -> None:
    target = Path('tests/test_task72_snapshot_shadow.py')
    if not target.is_file():
        raise SystemExit(f'Missing expected test file: {target}')

    source = target.read_text(encoding='utf-8')
    timestamp = '2026-12-26T00:00:00+00:00'
    replacements = {
        'or {"id": 11}': f'or {{"id": 11, "created_at": "{timestamp}"}}',
        'or {"id": 12}': f'or {{"id": 12, "created_at": "{timestamp}"}}',
        'or {"id": 13}': f'or {{"id": 13, "created_at": "{timestamp}"}}',
        'or {"id": 14}': f'or {{"id": 14, "created_at": "{timestamp}"}}',
    }

    for old, new in replacements.items():
        count = source.count(old)
        if count != 1:
            raise SystemExit(
                f'Expected exactly one occurrence of {old!r}, found {count}. '
                'No files were changed.'
            )

    backup = target.with_suffix(target.suffix + '.task83.bak')
    if not backup.exists():
        shutil.copy2(target, backup)

    updated = source
    for old, new in replacements.items():
        updated = updated.replace(old, new, 1)

    target.write_text(updated, encoding='utf-8')
    print(f'Updated test fixtures: {target}')
    print(f'Backup: {backup}')
    print('Updated four mocked persistence results to include created_at.')
    print('Production backend code was not modified.')


if __name__ == '__main__':
    main()
