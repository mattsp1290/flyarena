import { render, screen } from '@testing-library/svelte';
import { describe, expect, it } from 'vitest';
import App from '../src/App.svelte';

describe('Circuit lab', () => {
  it('presents the experiment and truthful model ledger', () => {
    render(App);
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('when a circuit goes quiet');
    expect(screen.getByRole('complementary', { name: 'Experiment controls' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Model ledger' })).toHaveTextContent('not a measured fly connectome');
    expect(screen.getByLabelText('Access token')).toHaveAttribute('type', 'password');
    expect(screen.getByRole('button', { name: /Train & probe/ })).toBeInTheDocument();
  });
});
