from langlet import parse_conllu_lines, iter_conllu


def test_conllu_ignores_multiword_ranges_and_empty_nodes():
    lines = [
      '# newdoc id = A\n',
      '1-2\tcan\'t\t_\t_\t_\t_\t_\t_\t_\t_\n',
      '1\tcan\tcan\tAUX\t_\tNumber=Sing\t2\taux\t_\t_\n',
      '1.1\textra\t_\tX\t_\t_\t_\t_\t_\t_\n',
      '2\tgo\tgo\tVERB\t_\tNumber=Sing\t0\troot\t_\t_\n',
      '\n',
    ]
    ss = list(parse_conllu_lines(lines))
    assert len(ss) == 1
    assert len(ss[0].tokens) == 2
    assert ss[0].document_id == 'A'
    assert ss[0].tokens[0].number == 'Sing'
    assert ss[0].tokens[0].head == 2
