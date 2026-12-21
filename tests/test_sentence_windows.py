import sentence_windows as windows


def test_sentence_boundaries_keep_abbreviations_and_initials():
    text = 'Dr. A. Smith studied at St. Andrews. He returned in 1522.'
    assert [text[a:b] for a, b in windows.sentence_spans(text)] == [
        'Dr. A. Smith studied at St. Andrews.', 'He returned in 1522.']


def test_windows_overlap_at_sentence_boundaries_and_keep_source_text():
    text = 'One two three four. Five six seven eight. Nine ten eleven twelve. Thirteen fourteen fifteen sixteen.'
    articles = [{'title': 'History', 'text': text}]
    chunks, units = windows.make_windows(articles, target_words=8, overlap=1)
    assert [(c['unit_start'], c['unit_end']) for c in chunks] == [(0, 2), (1, 3), (2, 4)]
    assert len({c['chunk_id'] for c in chunks}) == 3
    assert all(c['text'] == text[c['start_char']:c['end_char']] for c in chunks)


def test_long_ocr_sentence_is_bounded_without_losing_words():
    text = ' '.join(f'word{i}' for i in range(53))
    units = windows.bounded_units(text, 10)
    assert max(len(text[a:b].split()) for a, b in units) <= 10
    assert [word for a, b in units for word in text[a:b].split()] == text.split()
    ranges = windows.window_ranges(text, units, 10, overlap=100)
    assert ranges[-1][1] == len(units)


def test_neighbor_expansion_merges_overlaps_and_respects_word_budget():
    text = 'One two three four. Five six seven eight. Nine ten eleven twelve. Thirteen fourteen fifteen sixteen.'
    articles = [{'title': 'History', 'text': text}]
    chunks, units = windows.make_windows(articles, target_words=8, overlap=1)
    selected = windows.select_contexts(chunks, articles, units, word_budget=12, neighbors=1)
    assert sum(len(c['text'].split()) for c in selected) <= 12
    assert selected[0]['unit_start'] == 0 and selected[0]['unit_end'] == 3
    assert all(c['text'] == text[c['start_char']:c['end_char']] for c in selected)


def test_neighbor_expansion_falls_back_to_core_when_budget_is_tight():
    text = 'One two three four. Five six seven eight. Nine ten eleven twelve.'
    articles = [{'title': 'History', 'text': text}]
    chunks, units = windows.make_windows(articles, target_words=4, overlap=0)
    selected = windows.select_contexts(chunks[1:2], articles, units, word_budget=4, neighbors=1)
    assert selected[0]['text'] == 'Five six seven eight.'


def test_context_merge_never_crosses_article_boundaries():
    articles = [{'title': 'A', 'text': 'First article.'}, {'title': 'B', 'text': 'Second article.'}]
    chunks, units = windows.make_windows(articles)
    selected = windows.select_contexts(chunks, articles, units)
    assert len(selected) == 2
    assert {c['title'] for c in selected} == {'A', 'B'}


def test_embedding_cache_checks_title_text_and_model_revision(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import torch
    calls = []
    class Encoder:
        max_seq_length = 256
        revision = 'revision-1'
        def __getitem__(self, index):
            return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash=self.revision)))
        def get_sentence_embedding_dimension(self):
            return 2
        def encode(self, texts, **kwargs):
            calls.append(texts)
            return torch.tensor([[1.0, 0.0]] * len(texts))
    encoder = Encoder()
    monkeypatch.setattr(windows, 'get_bi_encoder', lambda name: encoder)
    monkeypatch.setattr(windows, 'DEVICE', torch.device('cpu'))
    config = {'rrf': {'dense_model_name': 'test-encoder'}}
    articles = [{'title': 'Historical title', 'text': 'A first sentence.'}]
    windows.build_sentence_index(articles, config, tmp_path)
    windows.build_sentence_index(articles, config, tmp_path)
    assert len(calls) == 1
    assert calls[0][0].startswith('Historical title\n')
    articles[0]['text'] = 'A changed sentence.'
    windows.build_sentence_index(articles, config, tmp_path)
    encoder.revision = 'revision-2'
    windows.build_sentence_index(articles, config, tmp_path)
    assert len(calls) == 3
