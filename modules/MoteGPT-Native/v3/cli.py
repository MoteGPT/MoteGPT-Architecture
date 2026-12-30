"""Opt-in local V3 preview. Keeps model generation and deterministic operations distinct."""
from pathlib import Path
import argparse
from .evidence import Document, read_file, CONTROL
from .expressions import expression

def local_path(raw):
    raw=raw.strip().strip('"')
    if not raw or raw.replace('/','\\').startswith('\\\\'):
        raise ValueError('Укажи путь к локальному файлу.')
    return Path(raw).expanduser()

def explain(document,question):
    found=document.lookup(question)
    if found.status=='unsupported':
        return 'Нужны один идентификатор и числовое поле, например «Какой код заказа 421?»'
    if found.status=='missing':return '[Поиск] В документе нет проверяемой записи.'
    label=('[Поиск] '+found.value if found.status=='verified' else '[Поиск] Ответ неоднозначен. Проверь записи.')
    return label+''.join(f'\n  L{h.line}  {h.text}' for h in found.sources)

class Session:
    def __init__(self,args):
        self.args=args
        self.doc=None
        self.engine=None
        self.stream=None
        self.reader=None
        self.experts=None

    def attach(self,path):
        doc=Document(read_file(local_path(path)))
        self.doc=doc
        self.experts=None
        return f'Открыто строк: {len(doc.text.splitlines())}. /ask для поиска поля, /find для фрагментов, /long для всей записи.'

    def ensure_model(self,long=False):
        if self.engine is not None or long and self.stream is not None:return
        import torch
        from v25.architecture import load_reviewed,Engine25,Profile
        from .stream import StreamEngine
        if self.stream is None:
            device=self.args.device
            if device=='auto':
                device='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3 else 'cpu'
            if device=='cpu':torch.set_num_threads(2)
            m=load_reviewed(device)
            if self.args.weights=='day-best':
                from .selected import apply_best
                apply_best(m)
            self.stream=StreamEngine(m,method=self.args.rope)
        if long:return
        m=self.stream.model
        device=self.stream.device.type
        auto=self.args.engine=='auto' and device=='cuda' and self.args.question is None
        if self.args.engine=='graph' or auto:
            if device!='cuda':raise ValueError('Для режима graph нужен GPU.')
            from .graph import DecodeGraph
            try:
                self.engine=DecodeGraph(m)
            except RuntimeError as err:
                if not auto:raise
                print(f'Не удалось запустить CUDA Graph. Выбран режим V2.5. {err}')
                self.engine=Engine25(m,Profile.portable())
        else:
            self.engine=Engine25(m,Profile.portable())

    def reply(self,line):
        cmd,_,question=line.strip().partition(' ')
        if cmd=='/expert' or (not cmd.startswith('/') and getattr(self.args,'experts',False)):
            if self.experts is None:
                import torch
                from .experts import Experts
                torch.set_num_threads(2)
                self.experts=Experts()
            q=question if cmd=='/expert' else line.strip()
            result=self.experts.compute(q)
            if result is not None:return f'[{result[0]}] {result[1]}'
            if self.doc:
                hit=self.experts.lookup(self.doc.text,q)
                if hit.status=='table':
                    return f'[Таблица] {hit.answer}\n  L{hit.line}  {hit.quote}'
                if hit.status=='found':
                    return f'[Нейросеть · документ] {hit.answer}\n  L{hit.line}  {hit.quote}'
                if hit.status=='absent_key':return '[Документ] Идентификатор не найден.'
                if hit.status!='unsupported':return '[Документ] Не удалось однозначно определить значение. Проверь /find.'
            if cmd=='/expert':return 'Нет подходящего эксперта. Открой документ через /file или введи выражение.'
        if cmd=='/continue':
            from .stream import TOKEN,FRAME,MAX_POSITIONS
            text=question if question else self.doc.text if self.doc else ''
            if not text.strip():raise ValueError('Укажи начало текста или открой файл.')
            seq=TOKEN.encode(text).ids
            if not FRAME.isdisjoint(seq) or not seq or len(seq)+self.args.limit>MAX_POSITIONS:
                raise ValueError('Проверь служебные символы и длину текста с учётом ответа.')
            self.ensure_model(long=True)
            tokens=self.stream.generate_ids(seq,limit=self.args.limit,copy_memory=True)
            return '[Продолжение с памятью] '+CONTROL.sub('',TOKEN.decode(tokens))
        if cmd=='/assist':
            from .assist import calculation
            answer=calculation(question)
            if answer is not None:return '[Вычисление] '+answer
            if not self.doc:return 'Подходящего инструмента нет. Для обычной генерации отправь вопрос без команды.'
            hit=self.doc.lookup(question)
            if hit.status in ('verified','ambiguous'):return explain(self.doc,question)
            cmd='/reader'
        if cmd=='/python':return '[Вычисление] '+expression(question)
        if cmd=='/file':
            if not question:
                self.doc=None
                self.experts=None
                return 'Документ закрыт.'
            return self.attach(question)
        if cmd in ('/ask','/reader','/find','/long','/rag'):
            if not self.doc:raise ValueError('Сначала открой документ через /file.')
            if cmd=='/ask':return explain(self.doc,question)
            if cmd=='/reader':
                from .pointer import load,extract
                if self.reader is None:self.reader=load()
                hit=extract(self.reader,self.doc.text,question)
                if hit.status!='found':
                    return '[Нейросетевой указатель] Нет однозначного ответа.'
                return f'[Нейросетевой указатель] {hit.answer}\n  L{hit.line}  {hit.quote}'
            if cmd=='/find':
                hits=self.doc.search(question)
                return '\n'.join(f'L{x.line}  {x.text}' for x in hits) or 'Совпадений нет.'
        elif cmd.startswith('/'):
            raise ValueError('Доступны /file, /continue, /assist, /ask, /reader, /find, /rag, /long, /python и /quit.')
        else:question=line
        from .stream import format_prompt, TOKEN
        refs=''
        if cmd=='/rag':
            hits=self.doc.search(question)
            if not hits:return 'Совпадений нет.'
            pieces=[]
            numbers=[]
            for h in hits:
                if len(format_prompt(question,'\n'.join(pieces+[h.text])))+self.args.limit<=2048:
                    pieces.append(h.text)
                    numbers.append(str(h.line))
            if not pieces:raise ValueError('Отрывок не помещается в 2048.')
            refs=' · строки '+', '.join(numbers)
            context='\n'.join(pieces)
        elif cmd=='/long':context=self.doc.text
        else:context=''
        seq=format_prompt(question,context)
        if len(seq)+self.args.limit>(65536 if cmd=='/long' else 2048):
            raise ValueError('Превышено окно с учётом места для ответа. Используй /find или /rag.')
        self.ensure_model(long=cmd=='/long')
        engine=self.stream if cmd=='/long' else self.engine
        tokens=engine.generate_ids(seq,limit=self.args.limit)
        answer=CONTROL.sub('',TOKEN.decode(tokens)).strip() or '(пустой ответ)'
        return f'[Модель · вход {len(seq)}{refs}] {answer}'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file')
    p.add_argument('--experts',action='store_true')
    p.add_argument('--question')
    p.add_argument('--engine',choices=['auto','v25','graph'],default='auto')
    p.add_argument('--rope',choices=['mixed','native','linear','hybrid'],default='mixed')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--limit',type=int,default=48)
    p.add_argument('--weights',choices=['reviewed','day-best'],default='reviewed')
    args=p.parse_args()
    if not 1<=args.limit<=256:p.error('Лимит от 1 до 256.')
    app=Session(args)
    if args.file:print(app.attach(args.file))
    if args.question:
        print(app.reply(args.question))
        return
    print('MoteV3 · экспериментальный режим. Один вопрос за раз.')
    print('Автоматический выбор эксперта включён.' if args.experts else '/expert вопрос — выбор эксперта для одного запроса.')
    print('/file путь   /ask поле по ID   /find слова   /rag вопрос   /long вопрос   /continue начало текста')
    print('/assist вопрос   /reader поле по ID   /python выражение   /quit выход. Локальные инструменты помечены отдельно.')
    while True:
        try:
            q=input('> ').strip()
            if q=='/quit':return
            if q:print(app.reply(q))
        except (KeyboardInterrupt,EOFError):return
        except (ValueError,OSError,RuntimeError) as e:print('Ошибка.',e)

if __name__=='__main__':main()
