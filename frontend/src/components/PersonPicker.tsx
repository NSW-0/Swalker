import Autocomplete from '@mui/material/Autocomplete'
import TextField from '@mui/material/TextField'

// Names containing the typed text (case ignored), those starting with it first, so "ha" offers
// Hassan before Khaled.
function filterNames(names: string[], { inputValue }: { inputValue: string }) {
  const typed = inputValue.trim().toLowerCase()
  if (!typed) return names
  const starts: string[] = []
  const contains: string[] = []
  for (const name of names) {
    const lower = name.toLowerCase()
    if (lower.startsWith(typed)) starts.push(name)
    else if (lower.includes(typed)) contains.push(name)
  }
  return [...starts, ...contains]
}

// Picks someone already in the Archive. Typing filters the list, so a person can be found among
// the 124+ case files without scrolling.
export default function PersonPicker({
  people,
  value,
  onChange,
  error,
  helperText,
  autoFocus,
}: {
  people: string[]
  value: string // '' when no one is chosen
  onChange: (personId: string) => void
  error?: boolean
  helperText?: string
  autoFocus?: boolean
}) {
  return (
    <Autocomplete
      options={people}
      value={people.includes(value) ? value : null}
      onChange={(_, chosen) => onChange(chosen ?? '')}
      filterOptions={filterNames}
      autoHighlight
      noOptionsText="No case file by that name"
      sx={{ mt: 1 }}
      renderInput={(params) => (
        <TextField
          {...params}
          autoFocus={autoFocus}
          label="Person"
          placeholder="Type a name to search"
          error={error}
          helperText={helperText}
        />
      )}
    />
  )
}
