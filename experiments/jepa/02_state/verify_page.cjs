// Check arithmetic and control handlers without an external browser.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict"), path=require("node:path");
const html=fs.readFileSync(path.join(__dirname,'JEPA_连续状态实验.html'),'utf8');
const nodes={}, buttons=Array.from({length:4},()=>({setAttribute(k,v){this[k]=v}}));
const document={querySelectorAll:()=>buttons,getElementById(k){return nodes[k]??={checked:false,value:k==='seed'?'11':'',getContext:()=>({fillRect(){}})}}};
const ctx=vm.createContext({document,atob});
function js(s){return vm.runInContext(s,ctx)}
js(html.split('<script>')[1].split('</script>')[0]);
let checks=0;
const check=()=>{assert.ok(nodes.result.textContent.startsWith('三个人的位置都答对了。'));checks+=3;};
for(const seed of [11,23,37,53,71]){
 nodes.seed.value=String(seed);nodes.seed.onchange();
 for(let i=0;i<24;i++){
  for(let j=0;j<3;j++){
   buttons[j].onclick(); check();
   nodes.restart.onclick();nodes.step.onclick();nodes.finish.onclick();check();
  }
  nodes.other.onclick();
 }
 buttons[3].onclick();check();
 nodes.save.onclick();const v=js('M.slice()');
 nodes.clear.onclick();assert.ok(js('M.every(x=>x===0)'));nodes.restore.onclick();assert.deepEqual(js('M'),v);
 nodes.actor.value='20';nodes.verb.value='50';nodes.obj.value='24';nodes.push.onclick();
 assert.equal(js('answer(P,M,20)'),24);
 buttons[0].onclick();
}
const cut=js(`(()=>{const a=[];for(const seed of [11,23,37,53,71]){const p=load("indirect"+seed);a.push(CASES.map((set,i)=>set.slice(0,2).map(rows=>{let m=mem();for(const row of rows)m=advance(p,m,row,row[1]===54);return answer(p,m,PEOPLE[i][0])})))}return JSON.stringify(a)})()`);
const expected=fs.readFileSync(path.join(__dirname,'results','page_cut.json'),'utf8');
assert.deepEqual(JSON.parse(cut),JSON.parse(expected));
console.log('Controls and arithmetic OK.',checks,'normal readouts including repeated step tests and',240,'cut readouts.');
