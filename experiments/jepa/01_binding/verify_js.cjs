// Optional numerical cross-check of the local report in Node, without a browser or network.
// Uses a minimal object stand-in for controls. Does not test visual layout.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(process.argv[2]||path.join(__dirname,'JEPA_中文实验.html'),'utf8');
const examples=process.argv[3]||path.join(__dirname,'results','examples.csv.gz');
const data=fs.readFileSync(examples);
const raw=(examples.endsWith('.gz')?require('node:zlib').gunzipSync(data):data).toString('utf8').replace(/^\uFEFF/,'').trim().split(/\r?\n/);
// The generated CSV fields have no commas or inline newlines.
const head=raw.shift().split(','),rows=raw.map(r=>r.split(','));
const nodes={},buttons=Array.from({length:4},()=>({setAttribute(n,v){this[n]=v}}));
const document={getElementById(id){return nodes[id]??={value:id==='seed'?'11':''}},querySelectorAll(selector){return buttons}};
const ctx=vm.createContext({document,atob});
const code=html.split('<script>')[1].split('</script>')[0];
vm.runInContext(code,ctx);
let count=0;
for(const s of [11,23,37,53,71]){
    nodes.seed.value=String(s);
    nodes.seed.onchange();
    const expectedColumn=head.indexOf('jepa_'+s);
    for (let i=0;i<4;i++){
        buttons[i].onclick();
        const keys=[['held_base','held_swap'],['held_go','held_wish'],['6a','6b'],['9a','9b']][i];
        const groups=keys.map(k=>rows.filter(r=>r[0]===k).slice(0,32));
        for(let j=0;j<32;j++){
            const estimates=Array.from(nodes.stories.innerHTML.matchAll(/模型答<b>(.*?)<\/b>/g),m=>m[1]);
            assert.deepEqual(estimates,groups.map(g=>g[j][expectedColumn]));
            count+=2;
            nodes.reset.onclick();
            nodes.test.onclick();
            assert.equal(nodes.customOut.textContent,'模型预测为'+estimates[0]);
            nodes.next.onclick();
        }
        nodes.back.onclick();
        assert.ok(nodes.index.textContent.startsWith('题对 32 '));
    }
}
nodes.custom.value='超出格式';
nodes.test.onclick();
assert.ok(nodes.customOut.textContent.includes('六字'));
console.log(count,'predictions match the saved NumPy results. Control callbacks passed.');
